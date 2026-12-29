from collections.abc import Sequence
from dataclasses import dataclass
from math import comb
from statistics import fmean

from steering.guard import Review
from steering.reselection import Reselection


@dataclass(frozen=True)
class Panel:
    questions: tuple[str, ...]
    review: Review


@dataclass(frozen=True)
class ExitComparison:
    control: str
    trial: str
    lost: tuple[int, ...]
    recovered: tuple[int, ...]
    unreliable: tuple[int, ...]
    new_loops: tuple[int, ...]
    reduction: float
    wins: int
    losses: int
    probability: float
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class ExitDecision:
    selected: str
    threshold: float
    comparisons: tuple[ExitComparison, ...]


@dataclass(frozen=True)
class ExitReview:
    @staticmethod
    def compare(old: Review, new: Review, threshold: float) -> ExitComparison:
        pairs = list(zip(old.rows, new.rows, strict=True))
        lost = tuple(
            i for i, (a, b) in enumerate(pairs) if a.hit and not b.hit
        )
        gains = [i for i, (a, b) in enumerate(pairs) if not a.hit and b.hit]
        recovered = tuple(
            i
            for i in gains
            if new.rows[i].fidelity.repetition_rate <= 0.5
            and not new.rows[i].fidelity.empty
        )
        unreliable = tuple(
            i
            for i in gains
            if new.rows[i].fidelity.repetition_rate > 0.5
            or new.rows[i].fidelity.empty
        )
        new_loops = tuple(
            i
            for i, (a, b) in enumerate(pairs)
            if a.fidelity.repetition_rate <= 0.5 < b.fidelity.repetition_rate
        )
        kept = [(a.fidelity, b.fidelity) for a, b in pairs if a.hit and b.hit]
        diff = [
            a.fidelity.repetition_rate - b.fidelity.repetition_rate
            for a, b in pairs
        ]
        wins = sum(d > 0 for d in diff)
        losses = sum(d < 0 for d in diff)
        n = wins + losses
        probability = sum(comb(n, k) for k in range(wins, n + 1)) / (2**n)
        reasons: list[str] = []
        if lost or not new.rate:
            reasons.append("language")
        if new.matched < old.matched:
            reasons.append("specificity")
        if kept and fmean(b.similarity - a.similarity for a, b in kept) < 0:
            reasons.append("similarity")
        if (
            recovered
            and fmean(new.rows[i].fidelity.similarity for i in recovered)
            < Reselection().recovered_floor
        ):
            reasons.append("recovered_similarity")
        if (
            kept
            and fmean(b.missing_numbers - a.missing_numbers for a, b in kept)
            > 0
        ):
            reasons.append("numbers")
        if any(b.fidelity.empty for b in new.rows):
            reasons.append("empty")
        if unreliable:
            reasons.append("repetitive_recovery")
        if new_loops:
            reasons.append("loops")
        if new.score < old.score:
            reasons.append("quality")
        if fmean(diff) <= 0:
            reasons.append("repetition")
        if probability > threshold:
            reasons.append("uncertain")
        return ExitComparison(
            old.name,
            new.name,
            lost,
            recovered,
            unreliable,
            new_loops,
            fmean(diff),
            wins,
            losses,
            probability,
            tuple(reasons),
        )

    def decide(
        self, controls: Sequence[Panel], trials: Sequence[Panel]
    ) -> ExitDecision:
        if not controls or not trials:
            raise ValueError("Provide controls and trials")
        keys = controls[0].questions
        panels = [*controls, *trials]
        if (
            len(keys) < Reselection().minimum
            or len(set(keys)) != len(keys)
            or not all(keys)
            or any(
                p.questions != keys or len(p.review.rows) != len(keys)
                for p in panels
            )
        ):
            raise ValueError("Compare the same independent questions in order")
        Reselection.validate([p.review for p in panels])
        threshold = 0.05 / (len(controls) * len(trials))
        comparisons = tuple(
            self.compare(c.review, t.review, threshold)
            for t in trials
            for c in controls
        )
        rejected = {c.trial for c in comparisons if c.reasons}
        accepted = [t.review for t in trials if t.review.name not in rejected]
        winner = min(
            accepted, key=lambda r: r.repetition, default=controls[0].review
        )
        return ExitDecision(winner.name, threshold, comparisons)
