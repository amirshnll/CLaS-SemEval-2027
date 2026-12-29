from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite, sqrt
from statistics import fmean, stdev

from steering.guard import Review
from steering.ranking import Assessment


@dataclass(frozen=True)
class Comparison:
    name: str
    wins: int
    losses: int
    gain: float
    standard_error: float
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class Decision:
    winner: str
    comparisons: tuple[Comparison, ...]
    needs_review: bool


@dataclass(frozen=True)
class Reselection:
    minimum: int = 28
    tolerance: float = 0.03
    minimum_gain: float = 0.03
    uncertainty: float = 1.65
    recovered_floor: float = 0.8

    def __post_init__(self) -> None:
        if (
            self.minimum < 2
            or not 0 <= self.tolerance < 1
            or not 0 <= self.minimum_gain < 1
            or not 0 <= self.uncertainty < 10
            or not 0 <= self.recovered_floor <= 1
        ):
            raise ValueError("Invalid selection policy")

    @staticmethod
    def validate(reviews: Sequence[Review]) -> None:
        if (
            len(reviews) < 2
            or not reviews[0].rows
            or len({len(r.rows) for r in reviews}) != 1
            or len({r.name for r in reviews}) != len(reviews)
        ):
            raise ValueError("Expected distinct candidates on matched prompts")
        for review in reviews:
            for row in review.rows:
                f = row.fidelity
                if not (
                    isfinite(f.similarity)
                    and isfinite(f.margin)
                    and 0 <= f.repetition_rate <= 1
                    and 0 <= f.missing_numbers <= 1
                ):
                    raise ValueError("Invalid fidelity measurement")

    @staticmethod
    def utility(row: Assessment) -> float:
        f = row.fidelity
        penalty = 0.4 * (f.empty or f.repetition_rate > 0.25)
        return (
            row.hit * f.value
            + 0.15 * (f.margin > 0)
            - penalty
            - 0.2 * f.repetition_rate
        )

    @staticmethod
    def unresolved(review: Review) -> bool:
        return review.rate < 0.5 or review.repetition > 0.25

    @classmethod
    def finalists(cls, reviews: Sequence[Review]) -> list[str]:
        cls.validate(reviews)
        ranked = sorted(
            reviews[1:],
            key=lambda r: (fmean(map(cls.utility, r.rows)), r.rate),
            reverse=True,
        )
        names = [reviews[0].name, ranked[0].name]
        if cls.unresolved(reviews[0]):
            reserve = next((r for r in ranked[1:] if r.rate >= 0.5), None)
            if reserve is not None:
                names.append(reserve.name)
        return names

    def compare(self, old: Review, new: Review) -> Comparison:
        differences = [
            self.utility(b) - self.utility(a)
            for a, b in zip(old.rows, new.rows, strict=True)
        ]
        gain = fmean(differences)
        error = stdev(differences) / sqrt(len(differences))
        reasons: list[str] = []
        if new.rate < old.rate:
            reasons.append("language")
        if new.matched < old.matched - 0.05:
            reasons.append("specificity")
        preserved = [
            b.fidelity.similarity - a.fidelity.similarity
            for a, b in zip(old.rows, new.rows, strict=True)
            if a.hit and b.hit
        ]
        recovered = [
            b.fidelity.similarity
            for a, b in zip(old.rows, new.rows, strict=True)
            if not a.hit and b.hit
        ]
        if preserved and fmean(preserved) < -self.tolerance:
            reasons.append("similarity")
        if recovered and fmean(recovered) < self.recovered_floor:
            reasons.append("recovered_similarity")
        if new.repetition > old.repetition + self.tolerance:
            reasons.append("repetition")
        if sum(r.fidelity.repetition_rate > 0.5 for r in new.rows) > sum(
            r.fidelity.repetition_rate > 0.5 for r in old.rows
        ):
            reasons.append("loops")
        if any(
            b.fidelity.empty and not a.fidelity.empty
            for a, b in zip(old.rows, new.rows, strict=True)
        ):
            reasons.append("empty")
        if gain - self.uncertainty * error <= self.minimum_gain:
            reasons.append("uncertain_gain")
        return Comparison(
            new.name,
            sum(d > 0 for d in differences),
            sum(d < 0 for d in differences),
            gain,
            error,
            tuple(reasons),
        )

    def decide(self, reviews: Sequence[Review]) -> Decision:
        self.validate(reviews)
        old = reviews[0]
        if len(old.rows) < self.minimum:
            raise ValueError("Insufficient independent confirmation prompts")
        comparisons = tuple(self.compare(old, r) for r in reviews[1:])
        accepted = [c for c in comparisons if not c.reasons]
        winner = (
            max(
                accepted,
                key=lambda c: c.gain - self.uncertainty * c.standard_error,
            ).name
            if accepted
            else old.name
        )
        selected = next(r for r in reviews if r.name == winner)
        return Decision(winner, comparisons, self.unresolved(selected))
