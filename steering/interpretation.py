import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import fmean

from steering.effects import Feedback
from steering.meaning import Fidelity
from steering.monitor import Monitor
from steering.ranking import Assessment
from steering.reselection import Reselection


@dataclass(frozen=True)
class Reading:
    before: float
    after: float
    downstream: float


@dataclass(frozen=True)
class Observation:
    question: int
    factor: float
    active: bool
    tokens: int
    row: Assessment
    readings: dict[int, Reading]

    @classmethod
    def load(cls, path: Path) -> list["Observation"]:
        records = json.loads(path.read_text(encoding="utf-8"))
        result = []
        for item in records:
            assessed = item["assessment"]
            row = Assessment(assessed["hit"], Fidelity(**assessed["fidelity"]))
            readings = {
                r["step"]: Reading(r["features"][0], r["after"][0], r["downstream"][0])
                for r in item["readings"]
            }
            result.append(
                cls(
                    item["question"],
                    item["factor"],
                    item["active"],
                    item["tokens"],
                    row,
                    readings,
                )
            )
        return result


@dataclass(frozen=True)
class MarginChange:
    n: int
    before: float | None
    after: float | None
    downstream: float | None


@dataclass(frozen=True)
class PulseChange:
    n: int
    language: float
    repetition: float
    similarity: float
    length: float
    utility: float
    readings: dict[int, MarginChange]


@dataclass(frozen=True)
class PulseAudit:
    step: int

    @staticmethod
    def margins(
        pairs: list[tuple[Observation, Observation]], step: int
    ) -> MarginChange:
        observed = [
            (a.readings[step], b.readings[step])
            for a, b in pairs
            if step in a.readings
            and step in b.readings
            and min(a.tokens, b.tokens) >= step
        ]
        if not observed:
            return MarginChange(0, None, None, None)
        return MarginChange(
            len(observed),
            fmean(b.before - a.before for a, b in observed),
            fmean(b.after - a.after for a, b in observed),
            fmean(b.downstream - a.downstream for a, b in observed),
        )

    def compare(self, rows: list[Observation], factor: float) -> PulseChange:
        lookup = {(r.question, r.factor): r for r in rows}
        if len(lookup) != len(rows) or factor not in (0.5, 1.5):
            raise ValueError("Check duplicate records and pulse strength")
        pairs: list[tuple[Observation, Observation]] = []
        for index in sorted({r.question for r in rows}):
            a = lookup.get((index, 1.0))
            b = lookup.get((index, factor))
            if a is None or b is None or a.active != b.active:
                raise ValueError("Incomplete paired pulse")
            if not a.active:
                continue
            if any(self.step not in r.readings or r.tokens < self.step for r in (a, b)):
                raise ValueError("Missing intervention reading")
            pairs.append((a, b))
        if not pairs:
            raise ValueError("No active questions")
        end = self.step + Feedback.duration
        return PulseChange(
            len(pairs),
            fmean(b.row.hit - a.row.hit for a, b in pairs),
            fmean(
                b.row.fidelity.repetition_rate - a.row.fidelity.repetition_rate
                for a, b in pairs
            ),
            fmean(
                b.row.fidelity.similarity - a.row.fidelity.similarity for a, b in pairs
            ),
            fmean(b.tokens - a.tokens for a, b in pairs),
            fmean(
                Reselection.utility(b.row) - Reselection.utility(a.row)
                for a, b in pairs
            ),
            {
                s: self.margins(pairs, s)
                for s in (self.step, end, end + 1, end + 8, end + 32)
            },
        )

    @classmethod
    def export(cls, study: Path, destination: Path) -> None:
        effects: dict[int, dict[float, object]] = {}
        for step in Feedback.steps:
            samples = Observation.load(study / f"pulse_{step}" / "samples.json")
            effects[step] = {}
            if not any(r.active for r in samples):
                continue
            for factor in (0.5, 1.5):
                result = cls(step).compare(samples, factor)
                effects[step][factor] = asdict(result)
                print(
                    step,
                    factor,
                    result.n,
                    result.language,
                    result.repetition,
                    result.utility,
                    flush=True,
                )
        destination.write_text(
            json.dumps(effects, allow_nan=False, indent=2), encoding="utf-8"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    with Monitor(args.out).stage("interpretation"):
        PulseAudit.export(args.study, args.out / "effects.json")


if __name__ == "__main__":
    main()
