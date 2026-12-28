from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn.functional import cosine_similarity

from steering.answer_model import Expectation
from steering.recurrence import Recurrence


@dataclass(frozen=True)
class TokenControl:
    relaxation: Tensor
    rescue: Tensor
    counts: Tensor
    total: Tensor

    @classmethod
    def build(
        cls, estimates: list[Expectation], device: torch.device
    ) -> "TokenControl":
        risk = torch.tensor(
            [
                0.5 * (1 - e.fluency) + 0.3 * e.repetition + 0.2 * (1 - e.relevance)
                for e in estimates
            ],
            device=device,
        )
        drift = torch.tensor([1 - e.language for e in estimates], device=device)
        return cls(
            0.06 + 0.24 * risk,
            0.06 + 0.22 * drift,
            torch.zeros_like(risk, dtype=torch.long),
            torch.zeros_like(risk),
        )

    def fork(self, rows: Tensor) -> "TokenControl":
        light = self.relaxation.index_select(0, rows)
        return TokenControl(
            light,
            self.rescue.index_select(0, rows),
            torch.zeros_like(light, dtype=torch.long),
            torch.zeros_like(light),
        )

    def adjust(
        self, history: Recurrence, states: Tensor, update: Tensor, base: Tensor
    ) -> Tensor:
        if (
            len(states) != len(self.total)
            or states.shape[0] != len(history.active)
            or update.shape != (len(states), states.size(-1))
        ):
            raise ValueError("Incompatible token feedback batch")
        if history.step <= 8:
            return base
        active = history.active & update.ne(0).any(1) & base.gt(0)
        alignment = cosine_similarity(states[:, -1].float(), update.float(), dim=1)
        signal = (alignment * 8.0).tanh()
        strength = (
            1.0
            - self.relaxation * signal.clamp_min(0)
            - self.rescue * signal.clamp_max(0)
        )
        adjusted = torch.where(active, base * strength, 0.0)
        self.counts.add_(active)
        self.total.add_(adjusted)
        return adjusted
