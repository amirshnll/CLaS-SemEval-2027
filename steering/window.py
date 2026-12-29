import torch
from torch import Tensor

from steering.impact import ImpactProbe, ImpactRule
from steering.recurrence import Recurrence


class Window:
    @staticmethod
    def width(
        period: int, recent: int, remaining: int, *, semantic: bool = False
    ) -> int:
        if period < 0 or not 0 <= recent <= 64 or remaining < 0:
            raise ValueError("Invalid repetition history or generation budget")
        if remaining < 8:
            return 0
        required = period + max(0, 24 - recent)
        floor = 24 if semantic else 8
        return min(remaining, 32, max(floor, 8 * ((required + 7) // 8)))


class AdaptiveProbe(ImpactProbe):
    def __init__(self, mask: Tensor, rule: ImpactRule | None) -> None:
        super().__init__(mask, rule, horizon=8)

    def windows(
        self, history: Recurrence, first: Tensor, remaining: int
    ) -> list[int]:
        recent = torch.stack(history.matches[-64:]).count_nonzero(0)
        return [
            Window.width(p, n, remaining)
            for p, n in zip(
                history.lag[first].tolist(),
                recent[first].tolist(),
                strict=True,
            )
        ]

    def improves(
        self,
        history: Recurrence,
        first: Tensor,
        current: Tensor,
        proposal: Tensor,
    ) -> Tensor:
        if self.preview is None:
            raise ValueError("Missing paired forecast for this intervention")
        widths = self.windows(
            history, first, self.preview.limit - history.step
        )
        indices = first.nonzero().flatten()
        horizons = indices.new_tensor(widths)
        allowed = torch.zeros_like(first)
        for width in sorted(set(widths) - {0}):
            rows = indices[horizons.eq(width)]
            selected = torch.zeros_like(first)
            selected[rows] = True
            futures = self.preview.rollout.predict(
                history,
                selected,
                current,
                proposal,
                width,
                self.preview.resume,
            )
            self.forecasts.update(zip(rows.tolist(), futures, strict=True))
            allowed[rows] = allowed.new_tensor([f.improves for f in futures])
        return allowed[first]
