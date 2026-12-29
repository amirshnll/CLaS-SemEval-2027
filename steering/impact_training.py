from collections.abc import Iterable
from dataclasses import dataclass
from typing import ClassVar

from steering.adaptive import Option
from steering.impact_pairs import Pair
from steering.impact_plan import ImpactPlan
from steering.ranking import Assessment
from steering.recovery import Recovery
from steering.response_effect import Observation
from steering.store import Identity


@dataclass(frozen=True)
class GradedAnswer:
    text: str
    assessment: Assessment
    relevance: int | None
    fluency: int | None

    def __post_init__(self) -> None:
        for score in (self.relevance, self.fluency):
            if score is not None and (
                type(score) is not int or not 0 <= score <= 2
            ):
                raise ValueError("Invalid response grade")


class ImpactTraining:
    minimum: ClassVar[int] = ImpactPlan.forecast_minimum

    def __init__(
        self,
        identity: Identity,
        option: Option,
        recovery: Recovery,
        reserved: Iterable[str],
    ) -> None:
        self.identity = identity
        self.option = option
        self.recovery = recovery
        self.reserved = {Observation.fingerprint(q) for q in reserved}
        self.questions: set[str] = set()
        self.rows: list[Observation] = []

    def add(
        self, pair: Pair, control: GradedAnswer, treatment: GradedAnswer
    ) -> None:
        key = Observation.fingerprint(pair.question)
        if key in self.reserved or key in self.questions:
            raise ValueError("Reserved or duplicate training question")
        if (pair.control, pair.treatment) != (control.text, treatment.text):
            raise ValueError("Grades belong to different answers")
        changed = pair.control != pair.treatment
        if (
            pair.point.applied
            or pair.point.step < 0
            or (changed and not pair.point.step)
        ):
            raise ValueError("Expected a shared prefix before intervention")
        if (
            changed
            and control.relevance is not None
            and control.fluency is not None
            and treatment.relevance is not None
            and treatment.fluency is not None
        ):
            self.rows.append(
                Observation.paired(
                    pair.question,
                    pair.point,
                    control.assessment,
                    treatment.assessment,
                    treatment.relevance - control.relevance,
                    treatment.fluency - control.fluency,
                )
            )
        self.questions.add(key)

    def fit(self, horizon: int = 8) -> ImpactPlan:
        if len(self.rows) < self.minimum:
            raise ValueError(
                f"Expected at least {self.minimum} complete training pairs"
            )
        return ImpactPlan(
            self.identity,
            self.option,
            self.recovery,
            tuple(sorted(self.questions)),
            tuple(self.rows),
            horizon,
        )
