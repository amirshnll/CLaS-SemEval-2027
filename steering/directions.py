from contextlib import ExitStack
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn.functional import normalize

from steering.decoder import Runtime, Tokens
from steering.moments import Profiles
from steering.transition import Transition


@dataclass(frozen=True)
class PairDirections:
    runtime: Runtime
    profiles: Profiles
    pairs: tuple[tuple[str, str], ...]

    def __post_init__(self) -> None:
        if not self.pairs or any(
            s == t
            or s not in self.profiles.codes
            or t not in self.profiles.codes
            for s, t in self.pairs
        ):
            raise ValueError(
                "Expected a distinct source and target per question"
            )

    def endpoints(self, data: Tensor, layer: int) -> tuple[Tensor, Tensor]:
        source, target = zip(*self.pairs, strict=True)
        return (
            data[[self.profiles.index(s) for s in source], layer],
            data[[self.profiles.index(t) for t in target], layer],
        )

    def difference(self, layer: int) -> Tensor:
        source, target = self.endpoints(self.profiles.residual, layer)
        return normalize(target - source, dim=1)

    @torch.inference_mode()
    def gains(self, batch: Tokens, layers: set[int]) -> dict[int, Tensor]:
        width = self.profiles.boundary.size(2)
        if (
            len(batch.ids) != len(self.pairs)
            or Transition.width(batch) < width
        ):
            raise ValueError("Missing or incompatible language templates")
        result: dict[int, Tensor] = {}
        with ExitStack() as stack:
            for index in layers:

                def measure(
                    module: nn.Module,
                    inputs: tuple[Tensor, ...],
                    output: Tensor,
                    i: int = index,
                ) -> None:
                    source, target = self.endpoints(self.profiles.boundary, i)
                    difference = target - source
                    distance = (
                        (output[:, -width:].float() - source) * difference
                    ).sum((1, 2))
                    progress = distance / difference.square().sum(
                        (1, 2)
                    ).clamp_min(1e-8)
                    result[i] = (1.0 - progress * 0.65).clamp(0.5, 1.35)

                block = self.runtime.decoder.layer(index).block
                stack.enter_context(block.register_forward_hook(measure))
            self.runtime.decoder.logits(batch)
        return result
