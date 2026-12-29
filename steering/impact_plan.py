import re
from dataclasses import asdict, dataclass
from typing import ClassVar

import torch

from steering.adaptive import Option
from steering.competition import Model
from steering.impact import ImpactProbe
from steering.joint_effect import Adaptation
from steering.recovery import Recovery
from steering.refinement import Refinement
from steering.response_effect import Observation, ResponseEffect
from steering.store import Identity


@dataclass(frozen=True)
class ImpactPlan:
    identity: Identity
    option: Option
    recovery: Recovery
    questions: tuple[str, ...]
    rows: tuple[Observation, ...]
    horizon: int = 0
    adaptation: Adaptation | None = None
    refinement: Refinement | None = None
    forecast_minimum: ClassVar[int] = 300

    def __post_init__(self) -> None:
        ImpactProbe.check_horizon(self.horizon)
        if self.refinement is not None and self.adaptation is None:
            raise ValueError("Refinement requires adaptive calibration")
        if self.horizon and (
            len(self.rows) < self.forecast_minimum
            or self.option.method not in {"stream", "fixed"}
        ):
            raise ValueError(
                "Paired forecasts require continuous "
                "steering and 300 observations"
            )
        if (
            self.identity.model != Model.LLAMA.value
            or self.identity.revision != Model.LLAMA.revision
            or not self.recovery.escape
            or not self.recovery.min_matches
            or len(set(self.questions)) != len(self.questions)
            or not all(re.fullmatch("[a-f0-9]{64}", s) for s in self.questions)
            or not {row.question for row in self.rows}.issubset(self.questions)
        ):
            raise ValueError("Invalid training population or intervention")
        ResponseEffect.fit(self.rows)
        if self.adaptation is not None:
            if self.horizon != 8:
                raise ValueError("Adaptive horizons start at eight tokens")
            self.adaptation.validate(self.option, self.questions, self.rows)

    def build(
        self, device: torch.device, questions: list[str]
    ) -> ResponseEffect:
        ids = [Observation.fingerprint(q) for q in questions]
        if set(self.questions).intersection(ids):
            raise ValueError(
                "Impact training and evaluation questions overlap"
            )
        return ResponseEffect.fit(self.rows, device)

    def route(self) -> dict[str, object]:
        return {
            "option": asdict(self.option),
            "recovery": asdict(self.recovery),
            "impact": asdict(self) | {"fields": ImpactProbe.fields},
        }

    @classmethod
    def read(cls, record: dict[str, object], key: Identity) -> "ImpactPlan":
        option = record.get("option")
        recovery = record.get("recovery")
        population = record.get("questions")
        samples = record.get("rows")
        horizon = record.get("horizon", 0)
        if (
            record.get("identity") != asdict(key)
            or not isinstance(horizon, int)
            or record.get("fields") != list(ImpactProbe.fields)
            or not isinstance(option, dict)
            or not isinstance(recovery, dict)
            or not isinstance(population, list)
            or not isinstance(samples, list)
        ):
            raise ValueError("Incompatible intervention records")
        try:
            rows = tuple(
                Observation(
                    r["question"], tuple(r["features"]), tuple(r["effects"])
                )
                for r in samples
            )
            return cls(
                key,
                Option(**option),
                Recovery(**recovery),
                tuple(population),
                rows,
                horizon,
                Adaptation.read(record["adaptation"])
                if record.get("adaptation") is not None
                else None,
                Refinement.read(record.get("refinement")),
            )
        except (KeyError, TypeError) as error:
            raise ValueError("Malformed impact parameters") from error
