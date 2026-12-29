from dataclasses import dataclass

import torch
from torch import Tensor

from steering.recurrence import Recurrence


@dataclass(frozen=True)
class PhraseGuard:
    words: Tensor
    span: int
    strength: float

    def __post_init__(self) -> None:
        if (
            self.words.ndim != 1
            or self.words.dtype != torch.bool
            or not self.words.numel()
            or not 2 <= self.span <= 12
            or not 0 < self.strength <= 1
        ):
            raise ValueError("Invalid phrase control settings")

    def delays(self, history: Recurrence) -> Tensor:
        if self.words.device != history.tokens.device:
            raise ValueError("Word boundaries and history must share a device")
        if history.step <= self.span:
            return torch.zeros_like(history.lag)
        tokens = history.tokens[:, -(history.horizon + self.span) :]
        spans = tokens.unfold(1, self.span, 1)
        matched = spans[:, :-1].eq(spans[:, -1:]).all(2)
        following = tokens[:, self.span :]
        eligible = matched & self.words[following.clamp_min(0)]
        delay = eligible.flip(1).int().argmax(1) + 1
        return torch.where(history.active & eligible.any(1), delay, 0)

    def correction(self, past: Tensor, current: Tensor) -> Tensor:
        energy = past.square().sum(1).clamp_min(1e-8)
        shared = ((past * current).sum(1) / energy).clamp(0, 1)
        return (self.strength * shared)[:, None] * past
