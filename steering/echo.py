from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class EchoPairs:
    original: tuple[int, ...]
    repeated: tuple[int, ...]

    @property
    def mass(self) -> int:
        return len(self.repeated)

    @classmethod
    def match(cls, tokens: Sequence[int], width: int = 8) -> "EchoPairs":
        if type(width) is not int or width < 2:
            raise ValueError("Expected a multi-token continuation")
        first: dict[tuple[int, ...], int] = {}
        original, repeated = [], []
        for i in range(len(tokens) - width):
            stop = i + width + 1
            key = tuple(tokens[i:stop])
            start = first.setdefault(key, i)
            if i - start > width:
                original.append(start)
                repeated.append(i)
        return cls(tuple(original), tuple(repeated))

    @staticmethod
    def weights(
        samples: Sequence["EchoPairs"],
        offsets: Sequence[int],
        length: int,
        device: torch.device,
    ) -> Tensor:
        if not samples or length <= 0 or len(samples) != len(offsets):
            raise ValueError("Missing answer offsets or activations")
        rows = []
        for sample, offset in zip(samples, offsets, strict=True):
            if not sample.mass or offset < 0:
                raise ValueError("Expected a nonempty answer contrast")
            counts = [0] * length
            for first, later in zip(
                sample.original, sample.repeated, strict=True
            ):
                if not 0 <= first < later < length - offset:
                    raise ValueError("Contrast outside the answer")
                counts[offset + first] += 1
                counts[offset + later] -= 1
            rows.append([n / sample.mass for n in counts])
        return torch.tensor(rows, device=device, dtype=torch.float32)

    @staticmethod
    def reduce(states: Tensor, weights: Tensor) -> Tensor:
        if (
            states.ndim != 3
            or states.shape[:2] != weights.shape
            or states.device != weights.device
        ):
            raise ValueError("Incompatible continuation activations")
        return torch.bmm(weights.float().unsqueeze(1), states.float()).squeeze(
            1
        )
