import re
from dataclasses import asdict, dataclass

import torch

from steering.adaptive import Option
from steering.competition import Model
from steering.impact import ImpactProbe
from steering.recovery import Recovery
from steering.response_effect import Observation, ResponseEffect
from steering.store import Identity


@dataclass(frozen=True)
class ImpactPlan:
    identity: Identity
    option: Option
    recovery: Recovery
    questions: tuple[str, ...]
    rows: tuple[Observation, ...]

    def __post_init__(self) -> None:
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

    def build(self, device: torch.device, questions: list[str]) -> ResponseEffect:
        ids = [Observation.fingerprint(q) for q in questions]
        if set(self.questions).intersection(ids):
            raise ValueError("Impact training and evaluation questions overlap")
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
        if (
            record.get("identity") != asdict(key)
            or record.get("fields") != list(ImpactProbe.fields)
            or not isinstance(option, dict)
            or not isinstance(recovery, dict)
            or not isinstance(population, list)
            or not isinstance(samples, list)
        ):
            raise ValueError("Incompatible intervention records")
        try:
            rows = tuple(
                Observation(r["question"], tuple(r["features"]), tuple(r["effects"]))
                for r in samples
            )
            return cls(
                key, Option(**option), Recovery(**recovery), tuple(population), rows
            )
        except (KeyError, TypeError) as error:
            raise ValueError("Malformed impact parameters") from error
