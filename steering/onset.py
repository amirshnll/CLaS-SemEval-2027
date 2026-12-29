import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from itertools import groupby
from math import isfinite
from pathlib import Path
from statistics import fmean

import torch

from steering.competition import Corpus, Model
from steering.decoder import Precision, Runtime
from steering.guard import Review
from steering.language import Detector
from steering.meaning import Encoder
from steering.monitor import Monitor
from steering.prefix import Prefix, PulseBatch
from steering.selection import Development, Evaluator, Trial
from steering.store import PlanStore
from steering.transition import Transition


@dataclass(frozen=True)
class Dose:
    layer: int
    strength: float
    final: float

    def __post_init__(self) -> None:
        if (
            self.layer < 0
            or min(self.final, self.strength) <= 0
            or not isfinite(self.cost)
        ):
            raise ValueError("Invalid activation scale")

    @property
    def cost(self) -> float:
        return self.strength * (4 + self.final)

    def apply(self, transition: Transition) -> Prefix:
        if self.layer != transition.layer:
            raise ValueError("Wrong layer for this transition")
        return transition.prefix(self.strength, self.final)


@dataclass(frozen=True)
class Search:
    runtime: Runtime
    evaluator: Evaluator
    shifts: dict[int, Transition]

    @staticmethod
    def grid(layer: int) -> list[Dose]:
        return [
            Dose(layer, x, y)
            for x in (1.0, 1.5, 2.0, 2.5, 3.0, 3.5)
            for y in (0.5, 1.0)
        ]

    @staticmethod
    def utility(review: Review) -> float:
        bad = fmean(
            r.fidelity.repetition_rate > 0.25 or r.fidelity.empty
            for r in review.rows
        )
        return (
            review.score
            - 0.4 * bad
            - 0.2 * review.repetition
            + 0.15 * review.matched
        )

    @classmethod
    def shortlist(cls, initial: dict[Dose, Review], count: int) -> list[Dose]:
        return sorted(
            initial, key=lambda d: (-cls.utility(initial[d]), d.cost)
        )[:count]

    @classmethod
    def best(
        cls, initial: dict[Dose, Review], confirmed: dict[Dose, Review]
    ) -> Dose:
        def score(d: Dose) -> tuple[float, float]:
            return (
                0.2 * cls.utility(initial[d])
                + 0.8 * cls.utility(confirmed[d]),
                -d.cost,
            )

        return max(confirmed, key=score)

    def rank(
        self, trial: Trial, choices: Sequence[Dose]
    ) -> dict[Dose, Review]:
        decoder = self.runtime.decoder
        results: dict[Dose, Review] = {}
        size = 48 // len(trial.prompts.ids)
        if not size:
            raise ValueError("Use up to 48 development questions")

        def index(d: Dose) -> int:
            return d.layer

        for layer, current in groupby(sorted(choices, key=index), key=index):
            items = list(current)
            for start in range(0, len(items), size):
                stop = start + size
                group = items[start:stop]
                batch = PulseBatch.expand(
                    trial.prompts, [d.apply(self.shifts[layer]) for d in group]
                )
                with batch.apply(decoder.layer(layer).block):
                    ids = decoder.generate(batch.tokens, trial.limit)
                values = self.evaluator.assess(
                    trial.reference, self.runtime.decode(ids)
                )
                stride = len(group)
                for i, d in enumerate(group):
                    results[d] = Review(str(d), tuple(values[i::stride]))
        return results

    @classmethod
    def report(cls, results: dict[Dose, Review]) -> list[dict[str, object]]:
        return [
            {"dose": asdict(d), "utility": cls.utility(r), **r.report()}
            for d, r in results.items()
        ]

    def fit(
        self, screen: Trial, confirm: Trial, guard: Trial, root: Path
    ) -> Prefix:
        monitor = Monitor(root)
        with monitor.stage("screen"):
            trials = self.rank(
                screen, [d for i in self.shifts for d in self.grid(i)]
            )
            best = [
                self.shortlist(
                    {d: r for d, r in trials.items() if d.layer == i}, 4
                )
                for i in self.shifts
            ]
            layers = sorted(
                best, key=lambda group: -self.utility(trials[group[0]])
            )[:3]
        with monitor.stage("confirm"):
            refined = self.rank(
                confirm, [d for group in layers for d in group]
            )
            finalists = self.shortlist(refined, 3)
        with monitor.stage("guard"):
            checked = self.rank(guard, finalists)
            selected = self.best(refined, checked)
            result = {
                "selected": asdict(selected),
                "screen": self.report(trials),
                "confirmation": self.report(refined),
                "guard": self.report(checked),
            }
            (root / "tuning.json").write_text(
                json.dumps(result, indent=2, allow_nan=False), encoding="utf-8"
            )
            print(
                self.evaluator.target,
                selected,
                checked[selected].rate,
                checked[selected].matched,
                checked[selected].repetition,
                flush=True,
            )
            return selected.apply(self.shifts[selected.layer])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model", required=True, type=Model, choices=[Model.LLAMA, Model.AYA]
    )
    parser.add_argument("--precision", type=Precision, default=Precision.BF16)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--source", required=True)
    parser.add_argument("--targets", nargs="+", required=True)
    parser.add_argument("--reports", required=True, type=Path)
    parser.add_argument("--plans", required=True, type=Path)
    parser.add_argument("--train-dir", type=Path, default=Path("data/train"))
    parser.add_argument("--calibration-dir", type=Path, required=True)
    parser.add_argument("--selection-dir", type=Path, required=True)
    parser.add_argument("--guard-dir", type=Path, required=True)
    parser.add_argument("--layers", type=int, nargs="+", required=True)
    args = parser.parse_args()
    model: Model = args.model
    monitor = Monitor(args.reports)
    device = torch.device("cuda", args.device)
    train = Corpus(args.train_dir)
    store = PlanStore(args.plans)
    source = args.source
    data = Development(
        Corpus(args.calibration_dir).lines(source),
        Corpus(args.selection_dir).lines(source),
    )
    longer = Corpus(args.guard_dir).lines(source)
    Development(data.screen + data.confirm, longer)
    with monitor.stage("load"):
        runtime = Runtime.load(
            model.value, model.revision, args.precision, device
        )
        encoder = Encoder.load(device)
        detector = Detector.load()
        (args.reports / "run.json").write_text(
            json.dumps(
                vars(args) | {"revision": model.revision},
                default=str,
                indent=2,
            ),
            encoding="utf-8",
        )
    with monitor.stage("reference"):
        screen = Trial.prepare(runtime, encoder, data.screen[:4], 32)
        confirm = Trial.prepare(runtime, encoder, data.confirm[:12], 64)
        guard = Trial.prepare(runtime, encoder, longer[:24], 128)
    for target in args.targets:
        key = model.identity(source, target, args.precision)
        with monitor.stage(key.pair + "_fit"):
            left, right = train.parallel(source, target, 32)
            shifts = Transition.fit(
                runtime.decoder,
                runtime.encode(left),
                runtime.encode(right),
                args.layers,
            )
        evaluator = Evaluator(encoder, detector, target)
        prefix = Search(runtime, evaluator, shifts).fit(
            screen, confirm, guard, args.reports / key.pair
        )
        store.save_prefix(key, prefix)


if __name__ == "__main__":
    main()
