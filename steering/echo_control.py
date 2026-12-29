from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from math import isfinite
from typing import ClassVar

import torch
from torch import Tensor, nn
from torch.nn.functional import normalize

from steering.escape import Escape
from steering.recurrence import Recurrence


@dataclass(frozen=True)
class EchoControl:
    layer: int
    shift: Tensor
    pressure: Tensor
    counts: Tensor
    opening: ClassVar[int] = 128
    width: ClassVar[int] = 6

    @classmethod
    def build(
        cls,
        layer: int,
        contrast: Tensor,
        languages: Tensor,
        strengths: Sequence[float],
    ) -> "EchoControl":
        if (
            layer < 0
            or not strengths
            or languages.ndim != 2
            or languages.shape != (len(strengths), contrast.numel())
            or contrast.ndim != 1
            or not contrast.numel()
            or contrast.device != languages.device
            or not all(isfinite(s) and s >= 0 for s in strengths)
            or not torch.isfinite(contrast).all()
            or not torch.isfinite(languages).all()
        ):
            raise ValueError("Invalid activation contrast or language axes")
        axes = normalize(languages.float(), dim=1)
        clean = Escape.perpendicular(contrast.float().expand_as(axes), axes)
        shift = clean * clean.new_tensor(strengths)[:, None]
        return cls(
            layer,
            shift,
            shift.new_zeros(len(shift)),
            shift.new_zeros(len(shift), dtype=torch.long),
        )

    def fork(self, rows: Tensor) -> "EchoControl":
        return EchoControl(
            self.layer,
            self.shift.index_select(0, rows),
            self.pressure.index_select(0, rows),
            self.counts.new_zeros(len(rows)),
        )

    def observe(self, history: Recurrence) -> Tensor:
        if history.active.shape != self.pressure.shape:
            raise ValueError("Mismatched activation and token history")
        if history.step > self.width:
            window = history.horizon + self.width
            spans = history.tokens[:, -window:].unfold(1, self.width, 1)
            repeated = spans[:, :-1].eq(spans[:, -1:]).all(2).any(1)
            signal = (history.active & repeated).float()
            self.pressure.lerp_(signal, 0.0625)
        strength = ((self.pressure - 0.1) / 0.5).clamp(0, 1)
        return torch.where(
            history.active & (history.step > self.opening), strength, 0.0
        )

    @contextmanager
    def attach(self, block: nn.Module, history: Recurrence) -> Iterator[None]:
        enabled = self.shift.ne(0).any(1)

        def steer(
            module: nn.Module, inputs: tuple[Tensor, ...], output: Tensor
        ) -> Tensor:
            if history.step == 0:
                return output
            if output.shape != (len(self.shift), 1, self.shift.size(1)):
                raise ValueError("Expected one cached state per response")
            strength = self.observe(history)
            if history.step <= self.opening:
                return output
            self.counts.add_(enabled & (strength > 0))
            delta = self.shift * strength[:, None]
            return output + delta[:, None, :].to(output.dtype)

        with block.register_forward_hook(steer):
            yield
