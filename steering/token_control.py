from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn.functional import cosine_similarity

from steering.answer_model import Expectation
from steering.recurrence import Recurrence


@dataclass(frozen=True)
class Envelope:
    prompt: float = 1.0
    opening: float = 1.0
    sustain: float = 1.0
    context: float = 1.0

    def __post_init__(self) -> None:
        if not 0 <= self.context <= 1 or not all(
            0 <= value <= 2
            for value in (self.prompt, self.opening, self.sustain)
        ):
            raise ValueError("Invalid steering multiplier")


@dataclass(frozen=True)
class TokenControl:
    relaxation: Tensor
    rescue: Tensor
    counts: Tensor
    total: Tensor
    taper: Tensor | None
    scale: Tensor | None = None
    envelope: Tensor | None = None
    context: Tensor | None = None

    @staticmethod
    def prompt_weights(
        envelopes: list[Envelope], content: Tensor | None, device: torch.device
    ) -> Tensor | None:
        if all(e.context == 1 for e in envelopes):
            return None
        if (
            content is None
            or content.ndim != 2
            or content.dtype != torch.bool
            or content.device != device
            or len(content) != len(envelopes)
            or not content.any(1).all()
            or content[:, -1].any()
        ):
            raise ValueError("Missing or incompatible question spans")
        context = content.flip(1).long().cumsum(1).flip(1).gt(0)
        weights = torch.tensor(
            [e.context for e in envelopes], device=device, dtype=torch.float32
        )
        return torch.where(context, weights[:, None], 1.0)

    @classmethod
    def build(
        cls,
        estimates: list[Expectation],
        device: torch.device,
        *,
        taper: list[bool] | None = None,
        scale: Tensor | None = None,
        envelopes: list[Envelope] | None = None,
        content: Tensor | None = None,
    ) -> "TokenControl":
        if taper is not None and len(taper) != len(estimates):
            raise ValueError("Expected one taper setting per question")
        if envelopes is not None and len(envelopes) != len(estimates):
            raise ValueError("Expected one steering schedule per question")
        risk = torch.tensor(
            [
                0.5 * (1 - e.fluency)
                + 0.3 * e.repetition
                + 0.2 * (1 - e.relevance)
                for e in estimates
            ],
            device=device,
        )
        drift = torch.tensor(
            [1 - e.language for e in estimates], device=device
        )
        if scale is not None and (
            scale.shape != drift.shape or scale.device != drift.device
        ):
            raise ValueError("Expected one steering scale per question")
        return cls(
            0.06 + 0.24 * risk,
            0.06 + 0.22 * drift,
            torch.zeros_like(risk, dtype=torch.long),
            torch.zeros_like(risk),
            torch.tensor(taper, device=device, dtype=torch.bool)
            if taper is not None
            else None,
            scale,
            risk.new_tensor(
                [(e.prompt, e.opening, e.sustain) for e in envelopes]
            )
            if envelopes is not None
            else None,
            cls.prompt_weights(envelopes, content, risk.device)
            if envelopes
            else None,
        )

    def fork(self, rows: Tensor) -> "TokenControl":
        light = self.relaxation.index_select(0, rows)
        return TokenControl(
            light,
            self.rescue.index_select(0, rows),
            torch.zeros_like(light, dtype=torch.long),
            torch.zeros_like(light),
            self.taper.index_select(0, rows)
            if self.taper is not None
            else None,
            self.scale.index_select(0, rows)
            if self.scale is not None
            else None,
            self.envelope.index_select(0, rows)
            if self.envelope is not None
            else None,
            self.context.index_select(0, rows)
            if self.context is not None
            else None,
        )

    def scheduled(self, history: Recurrence, base: Tensor) -> Tensor:
        if self.envelope is None:
            return base
        prompt, opening, sustain = self.envelope.unbind(1)
        if not history.step:
            return base * prompt
        if history.step <= 8:
            return torch.where(history.active, base * opening, 0.0)
        if history.step >= 24:
            return base * sustain
        return base * torch.lerp(opening, sustain, (history.step - 8) / 16)

    def adjust(
        self, history: Recurrence, states: Tensor, update: Tensor, base: Tensor
    ) -> Tensor:
        if (
            len(states) != len(self.total)
            or states.shape[0] != len(history.active)
            or update.shape != (len(states), states.size(-1))
        ):
            raise ValueError("Incompatible token feedback batch")
        base = self.scheduled(history, base)
        if history.step <= 8:
            return base
        active = history.active & update.ne(0).any(1) & base.gt(0)
        alignment = cosine_similarity(
            states[:, -1].float(), update.float(), dim=1
        )
        signal = (alignment * 8.0).tanh()
        strength = (
            1.0
            - self.relaxation * signal.clamp_min(0)
            - self.rescue * signal.clamp_max(0)
        )
        if self.taper is not None and history.step > 32:
            progress = min(1.0, (history.step - 32) / 96)
            strength = strength * (
                1.0 - 0.75 * progress * signal.clamp_min(0) * self.taper
            )
        if self.scale is not None:
            strength = strength * self.scale
        adjusted = torch.where(active, base * strength, 0.0)
        self.counts.add_(active)
        self.total.add_(adjusted)
        return adjusted
