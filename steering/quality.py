from collections.abc import Sequence
from dataclasses import dataclass
from random import Random
from statistics import fmean

from evaluate import harmonic
from steering.paired import Estimate


@dataclass(frozen=True)
class Ballot:
    hit: bool
    relevance: int | None
    fluency: int | None

    def __post_init__(self) -> None:
        if any(
            value not in (None, 0, 1, 2)
            for value in (self.relevance, self.fluency)
        ):
            raise ValueError("Expected a reference rating in the range 0 to 2")


@dataclass(frozen=True)
class Quality:
    language: float
    relevance: float
    fluency: float
    overall: float
    missing: tuple[int, int]

    @classmethod
    def measure(cls, rows: Sequence[Ballot]) -> "Quality":
        if not rows:
            raise ValueError("No ratings to compare")
        language = fmean(r.hit for r in rows)
        content = [r.relevance for r in rows if r.relevance is not None]
        writing = [r.fluency for r in rows if r.fluency is not None]
        relevance = fmean(content) / 2 if content else 0.0
        fluency = fmean(writing) / 2 if writing else 0.0
        missing = (len(rows) - len(content), len(rows) - len(writing))
        return cls(
            language,
            relevance,
            fluency,
            float(harmonic(language, relevance, fluency)),
            missing,
        )

    @classmethod
    def effect(
        cls,
        before: Sequence[Ballot],
        after: Sequence[Ballot],
        resamples: int = 10000,
        seed: int = 2027,
    ) -> Estimate:
        if not before or len(before) != len(after) or resamples < 100:
            raise ValueError(
                "Expected paired ratings and at least 100 resamples"
            )
        delta = cls.measure(after).overall - cls.measure(before).overall
        generator = Random(seed)
        draws = []
        for _ in range(resamples):
            ids = generator.choices(range(len(before)), k=len(before))
            a, b = (
                cls.measure([group[i] for i in ids])
                for group in (before, after)
            )
            draws.append(b.overall - a.overall)
        draws.sort()
        edge = resamples // 40
        return Estimate(delta, draws[edge], draws[-edge - 1])

    @classmethod
    def macro(cls, groups: Sequence[Sequence[Ballot]]) -> "Quality":
        if not groups:
            raise ValueError("No language pairs to aggregate")
        scores = [cls.measure(group) for group in groups]
        language = fmean(s.language for s in scores)
        relevance = fmean(s.relevance for s in scores)
        fluency = fmean(s.fluency for s in scores)
        return cls(
            language,
            relevance,
            fluency,
            float(harmonic(language, relevance, fluency)),
            (
                sum(s.missing[0] for s in scores),
                sum(s.missing[1] for s in scores),
            ),
        )
