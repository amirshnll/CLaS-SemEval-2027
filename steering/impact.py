from dataclasses import dataclass
from typing import ClassVar, Protocol

import torch
from torch import Tensor
from torch.nn.functional import cosine_similarity

from steering.recurrence import Recurrence


class ImpactRule(Protocol):
    def allow(self, features: Tensor) -> Tensor: ...


@dataclass(frozen=True)
class Intervention:
    step: int
    features: tuple[float, ...]
    applied: bool


class ImpactProbe:
    fields: ClassVar[tuple[str, ...]] = (
        "position",
        "log_period",
        "streak",
        "recent",
        "cumulative",
        "alignment",
        "alignment_change",
        "relative_change",
        "language",
        "echo_alignment",
    )

    def __init__(self, mask: Tensor, rule: ImpactRule | None = None) -> None:
        if (
            mask.ndim != 2
            or mask.dtype != torch.bool
            or not mask.numel()
            or not mask.any(1).all()
        ):
            raise ValueError("Expected a nonempty question mask per response")
        self.mask = mask
        self.rule = rule
        self.step = torch.zeros(len(mask), dtype=torch.long, device=mask.device)
        self.applied = torch.zeros_like(self.step, dtype=torch.bool)
        self.features = torch.zeros(len(mask), len(self.fields), device=mask.device)
        self.anchor: Tensor | None = None

    def begin(self, states: Tensor) -> None:
        if states.ndim != 3 or states.shape[:2] != self.mask.shape:
            raise ValueError("Question mask and prompt activations disagree")
        self.step.zero_()
        self.applied.zero_()
        self.features.zero_()
        total = states.masked_fill(~self.mask[:, :, None], 0).sum(
            1, dtype=torch.float32
        )
        self.anchor = total / self.mask.sum(1, keepdim=True)

    def choose(self, first: Tensor, values: Tensor) -> Tensor:
        if self.rule is None:
            return torch.zeros(len(values), dtype=torch.bool, device=values.device)
        return self.rule.allow(values)

    def select(
        self,
        history: Recurrence,
        ready: Tensor,
        streak: Tensor,
        recent: Tensor,
        current: Tensor,
        proposal: Tensor,
        echoes: Tensor,
        axis: Tensor,
    ) -> Tensor:
        if self.anchor is None:
            raise ValueError("Missing prompt activations")
        first = ready & self.step.eq(0)
        if first.any():
            original = current[first].float()
            candidate = proposal[first].float()
            question = self.anchor[first]
            alignment = cosine_similarity(original, question)
            total = torch.stack(history.matches).count_nonzero(0)
            values = torch.stack(
                (
                    torch.full_like(alignment, history.step / 1024),
                    history.lag[first].float().log1p(),
                    streak[first].float().log1p(),
                    recent[first] / 64,
                    total[first] / history.step,
                    alignment,
                    cosine_similarity(candidate, question) - alignment,
                    (candidate - original).norm(dim=1)
                    / original.norm(dim=1).clamp_min(1e-8),
                    cosine_similarity(original, axis.float()[None, :]),
                    cosine_similarity(echoes[first].float(), question),
                ),
                1,
            )
            if not torch.isfinite(values).all():
                raise ValueError("Nonfinite intervention features")
            accepted = self.choose(first, values)
            if (
                accepted.shape != (len(values),)
                or accepted.dtype != torch.bool
                or accepted.device != values.device
            ):
                raise ValueError(
                    "Expected one boolean decision for every new intervention"
                )
            self.applied[first] = accepted
            self.step[first] = history.step
            self.features[first] = values
        return torch.logical_and(ready, self.applied)

    def records(self) -> list[Intervention]:
        return [
            Intervention(step, tuple(row) if step else (), allowed)
            for step, row, allowed in zip(
                self.step.tolist(),
                self.features.tolist(),
                self.applied.tolist(),
                strict=True,
            )
        ]
