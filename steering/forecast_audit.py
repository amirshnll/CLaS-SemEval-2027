from collections.abc import Sequence
from dataclasses import dataclass
from itertools import takewhile

import torch
from torch import Tensor

from steering.impact import ImpactProbe, Intervention


class OppositeProbe(ImpactProbe):
    def __init__(
        self, mask: Tensor, decisions: Sequence[Intervention]
    ) -> None:
        super().__init__(mask)
        if len(mask) != len(decisions):
            raise ValueError("Missing decisions for paired replay")
        self.actions = torch.tensor(
            [not row.applied for row in decisions], device=mask.device
        )

    def choose(self, first: Tensor, values: Tensor) -> Tensor:
        return self.actions[first]


@dataclass(frozen=True)
class Agreement:
    expected: tuple[int, ...]
    actual: tuple[int, ...]

    @property
    def prefix(self) -> int:
        return sum(
            1
            for _ in takewhile(
                lambda pair: pair[0] == pair[1],
                zip(self.expected, self.actual),
            )
        )

    @property
    def exact(self) -> bool:
        return self.expected == self.actual


@dataclass(frozen=True)
class ForecastAudit:
    control: Agreement
    treatment: Agreement

    @classmethod
    def compare(
        cls,
        decision: Intervention,
        replay: Intervention,
        live: Sequence[int],
        other: Sequence[int],
    ) -> "ForecastAudit | None":
        step = decision.step
        if (
            step != replay.step
            or decision.features != replay.features
            or step < 0
            or step >= min(len(live), len(other))
            or (step and decision.applied == replay.applied)
            or live[:step] != other[:step]
            or (not step and (live != other or decision.forecast is not None))
        ):
            raise ValueError(
                "Expected opposite actions following an identical prefix"
            )
        forecast = decision.forecast
        if forecast is None:
            return None
        control, treatment = (
            (other, live) if decision.applied else (live, other)
        )
        a, b = forecast.control.tokens, forecast.treatment.tokens
        control_stop = step + len(a)
        treatment_stop = step + len(b)
        return cls(
            Agreement(a, tuple(control[step:control_stop])),
            Agreement(b, tuple(treatment[step:treatment_stop])),
        )
