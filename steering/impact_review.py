from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class Grade:
    relevance: int | None = None
    fluency: int | None = None

    def __post_init__(self) -> None:
        for value in (self.relevance, self.fluency):
            if value is not None and (
                type(value) is not int or not 0 <= value <= 2
            ):
                raise ValueError("Expected a judge rating from zero to two")


@dataclass(frozen=True)
class PairResult:
    question: str
    eligible: bool
    applied: bool
    control: str
    response: str
    before: Grade = Grade()
    after: Grade = Grade()


@dataclass(frozen=True)
class GradeChanges:
    valid: int
    gains: int
    losses: int

    @classmethod
    def count(
        cls, pairs: Sequence[tuple[int | None, int | None]]
    ) -> "GradeChanges":
        differences = [
            b - a for a, b in pairs if a is not None and b is not None
        ]
        return cls(
            len(differences),
            sum(x > 0 for x in differences),
            sum(x < 0 for x in differences),
        )


@dataclass(frozen=True)
class ImpactReview:
    eligible: int
    applied: int
    changed: int
    relevance: GradeChanges
    fluency: GradeChanges

    @property
    def preserved(self) -> bool:
        return self.changed > 0 and all(
            column.valid == self.changed and column.losses == 0
            for column in (self.relevance, self.fluency)
        )

    @classmethod
    def compare(cls, rows: Sequence[PairResult]) -> "ImpactReview":
        if (
            not rows
            or len({r.question for r in rows}) != len(rows)
            or any(
                not r.question
                or (r.applied and not r.eligible)
                or (not r.applied and r.control != r.response)
                for r in rows
            )
        ):
            raise ValueError(
                "Expected distinct paired questions and consistent decisions"
            )
        changed = [r for r in rows if r.control != r.response]
        return cls(
            sum(r.eligible for r in rows),
            sum(r.applied for r in rows),
            len(changed),
            GradeChanges.count(
                [(r.before.relevance, r.after.relevance) for r in changed]
            ),
            GradeChanges.count(
                [(r.before.fluency, r.after.fluency) for r in changed]
            ),
        )
