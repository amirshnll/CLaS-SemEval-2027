from collections.abc import Sequence
from dataclasses import asdict, dataclass
from math import isfinite
from statistics import fmean

from steering.meaning import Fidelity


@dataclass(frozen=True)
class Setting:
    layer: int
    samples: int
    scale: float
    steps: int
    context: float = 0.0
    mix: float = 0.0

    def __post_init__(self) -> None:
        if (
            self.layer < 0
            or not 0 <= self.mix <= 1
            or min(self.samples, self.steps) < 1
            or not (
                0 < self.scale and 0 <= self.context and isfinite(self.cost)
            )
        ):
            raise ValueError("Invalid steering parameters")

    @property
    def cost(self) -> float:
        return self.scale**2 * (self.steps + 8 * self.context**2)


@dataclass(frozen=True)
class Assessment:
    hit: bool
    fidelity: Fidelity


@dataclass(frozen=True)
class Ranking:
    setting: Setting
    rows: tuple[Assessment, ...]

    @property
    def rate(self) -> float:
        return fmean(r.hit for r in self.rows)

    @property
    def specificity(self) -> float:
        return fmean(r.fidelity.margin > 0 for r in self.rows)

    @property
    def score(self) -> float:
        return fmean(r.fidelity.value * r.hit for r in self.rows)

    def report(self) -> dict[str, object]:
        return {
            "setting": asdict(self.setting),
            "rate": self.rate,
            "score": self.score,
            "matched": self.specificity,
            "rows": [asdict(r) for r in self.rows],
        }

    @classmethod
    def group(
        cls, settings: Sequence[Setting], rows: Sequence[Assessment]
    ) -> list["Ranking"]:
        width = len(settings)
        if not width or not rows or len(rows) % width:
            raise ValueError("Expected complete groups of measurements")
        return [cls(s, tuple(rows[i::width])) for i, s in enumerate(settings)]

    @staticmethod
    def best(results: Sequence["Ranking"], count: int) -> list["Ranking"]:
        ordered = sorted(
            results, key=lambda r: (-r.score, -r.specificity, r.setting.cost)
        )
        picked: list[Ranking] = []
        for layer_limit in range(1, count + 1):
            for r in ordered:
                if (
                    r not in picked
                    and sum(p.setting.layer == r.setting.layer for p in picked)
                    < layer_limit
                ):
                    picked.append(r)
                    if len(picked) == count:
                        return picked
        return picked
