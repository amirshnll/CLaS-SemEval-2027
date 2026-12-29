import argparse
import json
from collections import Counter
from dataclasses import asdict, dataclass
from math import isclose, isfinite
from pathlib import Path
from statistics import fmean, median, pstdev

import torch

from steering.effects import EffectModel, Feedback
from steering.meaning import Fidelity
from steering.monitor import Monitor
from steering.ranking import Assessment
from steering.reselection import Reselection


@dataclass(frozen=True)
class Reading:
    before: float
    after: float
    downstream: float
    rival_margin: float = 0.0
    recurrence: float = 0.0

    @property
    def state(self) -> tuple[float, float, float]:
        return self.before, self.rival_margin, self.recurrence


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
                r["step"]: Reading(
                    r["features"][0],
                    r["after"][0],
                    r["downstream"][0],
                    r["features"][1],
                    r["features"][3],
                )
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
class HistoryContrast:
    active: int
    matches: list[tuple[int, int]]
    reduction_at_high_risk: int
    increase_at_high_risk: int

    @staticmethod
    def match(states: dict[int, Reading]) -> list[tuple[int, int]]:
        if len(states) < 2:
            return []
        threshold = median(s.recurrence for s in states.values())
        first = max(pstdev(s.before for s in states.values()), 1e-6)
        second = max(pstdev(s.rival_margin for s in states.values()), 1e-6)
        edges = []
        for i, a in states.items():
            if a.recurrence <= threshold:
                continue
            for j, b in states.items():
                if b.recurrence >= threshold:
                    continue
                distance = max(
                    abs(a.before - b.before) / first,
                    abs(a.rival_margin - b.rival_margin) / second,
                )
                if distance <= 0.25:
                    edges.append((distance, i, j))
        matches = []
        used: set[int] = set()
        for _, i, j in sorted(edges):
            if i not in used and j not in used:
                matches.append((i, j))
                used.update((i, j))
        return matches


@dataclass(frozen=True)
class PulseAudit:
    step: int

    def contrast(self, rows: list[Observation]) -> HistoryContrast:
        groups: dict[int, dict[float, Observation]] = {}
        for row in rows:
            group = groups.setdefault(row.question, {})
            if row.factor in group:
                raise ValueError("Duplicate pulse reading")
            group[row.factor] = row
        states: dict[int, Reading] = {}
        for question, group in groups.items():
            if (
                set(group) != {0.5, 1.0, 1.5}
                or len({r.active for r in group.values()}) != 1
            ):
                raise ValueError("Expected matched triples")
            if not group[1.0].active:
                continue
            if any(
                self.step not in r.readings or r.tokens < self.step
                for r in group.values()
            ):
                raise ValueError("Missing state before the pulse")
            baseline = group[1.0].readings[self.step]
            for branch in group.values():
                observed = branch.readings[self.step]
                if not all(
                    isfinite(a) and isclose(a, b, rel_tol=1e-4, abs_tol=1e-5)
                    for a, b in zip(
                        baseline.state, observed.state, strict=True
                    )
                ):
                    raise ValueError("Different states before treatment")
            states[question] = baseline
        matches = HistoryContrast.match(states)

        def action(question: int) -> float:
            utility = {
                k: Reselection.utility(r.row)
                for k, r in groups[question].items()
            }
            best, runner, _ = sorted(
                utility, key=utility.__getitem__, reverse=True
            )
            return (
                best
                if utility[best] - utility[runner] > Reselection().minimum_gain
                else 1.0
            )

        actions = [(action(i), action(j)) for i, j in matches]
        return HistoryContrast(
            len(states),
            matches,
            actions.count((0.5, 1.5)),
            actions.count((1.5, 0.5)),
        )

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
            if any(
                self.step not in r.readings or r.tokens < self.step
                for r in (a, b)
            ):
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
                b.row.fidelity.similarity - a.row.fidelity.similarity
                for a, b in pairs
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
        contrasts: dict[int, object] = {}
        for step in Feedback.steps:
            samples = Observation.load(
                study / f"pulse_{step}" / "samples.json"
            )
            contrasts[step] = asdict(cls(step).contrast(samples))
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
        destination.with_name("contrasts.json").write_text(
            json.dumps(contrasts, allow_nan=False, indent=2), encoding="utf-8"
        )


@dataclass(frozen=True)
class FeedbackAudit:
    model: EffectModel

    def explain(
        self, readings: list[list[dict[str, object]]]
    ) -> dict[str, dict[str, int]]:
        live = [
            r
            for question in readings
            for r in question
            if r["step"] in Feedback.steps
        ]
        if not live:
            return {"0.5": {}, "1.5": {}}
        states = torch.tensor(
            [r["features"] for r in live],
            dtype=torch.float32,
            device=self.model.center.device,
        )
        if states.shape != (len(live), 5) or not torch.isfinite(states).all():
            raise ValueError("Invalid recorded feedback features")
        forecast = self.model.predict(states)
        if forecast.choose().tolist() != [r["scale"] for r in live]:
            raise ValueError("Feedback does not match the recorded actions")
        reasons = forecast.reasons()
        return {
            "0.5": dict(Counter(left for left, _ in reasons)),
            "1.5": dict(Counter(right for _, right in reasons)),
        }

    @classmethod
    def export(cls, study: Path, validation: Path, destination: Path) -> None:
        values = json.loads(
            (study / "parameters.json").read_text(encoding="utf-8")
        )
        audit = cls(EffectModel.read(values, torch.device("cpu")))
        data = json.loads(
            (validation / "validation" / "feedback.json").read_text(
                encoding="utf-8"
            )
        )
        if len(data["readings"]) != len(data["answers"]):
            raise ValueError("Missing validation traces")
        report = audit.explain(data["readings"])
        destination.write_text(json.dumps(report, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", required=True, type=Path)
    parser.add_argument("--validation", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    with Monitor(args.out).stage("interpretation"):
        PulseAudit.export(args.study, args.out / "effects.json")
        if args.validation is not None:
            FeedbackAudit.export(
                args.study, args.validation, args.out / "feedback.json"
            )


if __name__ == "__main__":
    main()
