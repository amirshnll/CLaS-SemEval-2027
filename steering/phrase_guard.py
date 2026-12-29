from dataclasses import dataclass, replace

import torch
from torch import Tensor

from steering.recurrence import Recurrence


@dataclass(frozen=True)
class PhraseGuard:
    words: Tensor
    span: int
    strength: float
    enabled: Tensor | None = None

    def __post_init__(self) -> None:
        if (
            self.words.ndim != 1
            or self.words.dtype != torch.bool
            or not self.words.numel()
            or not 2 <= self.span <= 12
            or not 0 < self.strength <= 1
        ):
            raise ValueError("Invalid phrase control settings")

    @classmethod
    def llama(
        cls,
        vocabulary: dict[str, int],
        size: int,
        device: torch.device,
        enabled: list[bool],
        *,
        span: int,
        strength: float,
    ) -> "PhraseGuard":
        starts = [
            index
            for token, index in vocabulary.items()
            if token.startswith("Ġ") and len(token) > 1 and token[1].isalpha()
        ]
        if (
            not starts
            or not enabled
            or min(vocabulary.values()) < 0
            or max(vocabulary.values()) >= size
        ):
            raise ValueError("Incompatible Llama vocabulary or empty batch")
        words = torch.zeros(size, dtype=torch.bool, device=device)
        words[starts] = True
        return cls(
            words,
            span,
            strength,
            torch.tensor(enabled, dtype=torch.bool, device=device),
        )

    def fork(self, rows: Tensor) -> "PhraseGuard":
        if self.enabled is None:
            return self
        return replace(self, enabled=self.enabled.index_select(0, rows))

    def delays(self, history: Recurrence) -> Tensor:
        if self.words.device != history.tokens.device:
            raise ValueError("Word boundaries and history must share a device")
        active = history.active
        if self.enabled is not None:
            if (
                self.enabled.shape != active.shape
                or self.enabled.dtype != torch.bool
                or self.enabled.device != active.device
            ):
                raise ValueError("Expected one phrase setting per response")
            active = active & self.enabled
        if history.step <= self.span:
            return torch.zeros_like(history.lag)
        span = self.span
        window = history.horizon + span
        tokens = history.tokens[:, -window:]
        spans = tokens.unfold(1, span, 1)
        matched = spans[:, :-1].eq(spans[:, -1:]).all(2)
        following = tokens[:, span:]
        eligible = matched & self.words[following.clamp_min(0)]
        delay = eligible.flip(1).int().argmax(1) + 1
        return torch.where(active & eligible.any(1), delay, 0)

    def correction(self, past: Tensor, current: Tensor) -> Tensor:
        energy = past.square().sum(1).clamp_min(1e-8)
        shared = ((past * current).sum(1) / energy).clamp(0, 1)
        return (self.strength * shared)[:, None] * past
