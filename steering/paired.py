from collections.abc import Sequence
from dataclasses import dataclass
from math import comb, isfinite
from random import Random
from statistics import fmean


@dataclass(frozen=True)
class Estimate:
    delta: float
    lower: float
    upper: float

    @classmethod
    def cluster(
        cls,
        groups: Sequence[Sequence[float]],
        resamples: int = 10000,
        seed: int = 2027,
    ) -> "Estimate":
        if not groups or len(groups[0]) < 2 or resamples < 100:
            raise ValueError("Insufficient observations or resamples")
        if any(not isfinite(x) for group in groups for x in group):
            raise ValueError("Expected finite scores")
        questions = [fmean(values) for values in zip(*groups, strict=True)]
        generator = Random(seed)
        draws = sorted(
            fmean(generator.choices(questions, k=len(questions)))
            for _ in range(resamples)
        )
        edge = resamples // 40
        return cls(fmean(questions), draws[edge], draws[-edge - 1])


@dataclass(frozen=True)
class Comparison:
    wins: int
    losses: int
    probability: float
    change: Estimate

    @classmethod
    def language(
        cls, before: Sequence[bool], after: Sequence[bool]
    ) -> "Comparison":
        delta = [
            float(b) - float(a) for a, b in zip(before, after, strict=True)
        ]
        wins = delta.count(1.0)
        losses = delta.count(-1.0)
        pairs = wins + losses
        tail = sum(comb(pairs, k) for k in range(min(wins, losses) + 1))
        probability = min(1.0, 2 * tail / (1 << pairs))
        return cls(wins, losses, probability, Estimate.cluster([delta]))
