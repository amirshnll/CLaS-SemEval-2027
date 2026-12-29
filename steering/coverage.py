import argparse
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import torch

from clas.languages import TRACK_LANGS
from steering.competition import Corpus, Model, Track
from steering.decoder import Precision, Runtime
from steering.experiment import Experiment, Settings
from steering.language import Detector
from steering.meaning import Encoder
from steering.monitor import Monitor
from steering.multilingual import Candidate, Centers, Sweep
from steering.ranking import Ranking, Setting
from steering.selection import Development, Trial
from steering.store import PlanStore
from steering.tuning import Tuning


@dataclass(frozen=True)
class Coverage:
    destination: str

    @property
    def pairs(self) -> list[tuple[str, str]]:
        return list(
            dict.fromkeys(
                pair
                for name in ("t1", "t2", "t3")
                for pair in Track(name, self.destination).pairs()
            )
        )

    @property
    def sources(self) -> dict[str, str]:
        return {code: "de" if code == "en" else "en" for code in TRACK_LANGS}

    @staticmethod
    def candidates(
        targets: Sequence[str], layers: Sequence[int]
    ) -> list[Candidate]:
        options = [
            (1.0, 4, 1.0, 0.0),
            (1.5, 4, 0.5, 0.0),
            (2.0, 6, 0.0, 0.0),
            (2.0, 4, 0.5, 0.5),
            (3.0, 3, 0.0, 1.0),
            (5.0, 3, 0.0, 1.0),
        ]
        return [
            Candidate(t, Setting(i, 32, a, d, c, mix))
            for i in layers
            for t in targets
            for a, d, c, mix in options
        ]


@dataclass(frozen=True)
class Preparation:
    sweep: Sweep
    coverage: Coverage
    experiment: Experiment
    layers: list[int]

    def select(self, source: str, data: Development) -> dict[str, Ranking]:
        targets = [t for t, s in self.coverage.sources.items() if s == source]
        monitor = Monitor(self.experiment.reports / source)
        with monitor.stage("screen"):
            short = Trial.prepare(
                self.sweep.runtime, self.sweep.encoder, data.screen[:4], 22
            )
            initial = self.sweep.rank(
                source, short, Coverage.candidates(targets, self.layers)
            )
        with monitor.stage("confirm"):
            trials = Trial.prepare(
                self.sweep.runtime, self.sweep.encoder, data.confirm[:8], 56
            )
            finalists = [
                Candidate(t, r.setting)
                for t in targets
                for r in Ranking.best(initial[t], 3)
            ]
            final = self.sweep.rank(source, trials, finalists)
        result = {t: Tuning.choose(initial[t], final[t]) for t in targets}
        report = {
            t: {
                "selected": r.report(),
                "screen": [a.report() for a in initial[t]],
                "confirm": [a.report() for a in final[t]],
            }
            for t, r in result.items()
        }
        path = self.experiment.reports / source / "settings.json"
        path.write_text(
            json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
        )
        for t, r in result.items():
            print(source, t, r.setting, r.rate, round(r.score, 3), flush=True)
        return result

    @torch.inference_mode()
    def prepare(self, calibration: Corpus, selection: Corpus) -> None:
        chosen: dict[str, Ranking] = {}
        for source in dict.fromkeys(self.coverage.sources.values()):
            data = Development(
                calibration.lines(source), selection.lines(source)
            )
            chosen.update(self.select(source, data))
        settings = self.experiment.settings
        with Monitor(self.experiment.reports).stage("export"):
            for source, target in self.coverage.pairs:
                key = settings.model.identity(
                    source, target, settings.precision
                )
                vectors = self.sweep.centers.direction(source, target)
                prefix = vectors.prefix(chosen[target].setting)
                self.experiment.store.save_prefix(key, prefix)
                self.experiment.store.resolve(key, self.sweep.runtime.device)
        print(
            "Verified", len(self.coverage.pairs), "language pairs", flush=True
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model", required=True, type=Model, choices=[Model.LLAMA, Model.AYA]
    )
    parser.add_argument("--precision", type=Precision, default=Precision.BF16)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument(
        "--t3-target", default="ja", choices=["ja", "de", "ru"]
    )
    parser.add_argument("--reports", required=True, type=Path)
    parser.add_argument("--plans", required=True, type=Path)
    parser.add_argument("--train-dir", type=Path, default=Path("data/train"))
    parser.add_argument("--calibration-dir", type=Path, required=True)
    parser.add_argument("--selection-dir", type=Path, required=True)
    parser.add_argument(
        "--contrasts", type=Path, default=Path("contrasts.tsv")
    )
    parser.add_argument(
        "--layers", type=int, nargs="+", default=[10, 16, 19, 22]
    )
    parser.add_argument("--batch", type=int, default=56)
    args = parser.parse_args()
    monitor = Monitor(args.reports)
    device = torch.device("cuda", args.device)
    model: Model = args.model
    coverage = Coverage(args.t3_target)
    settings = Settings(
        model, args.precision, Track("t3", args.t3_target), args.batch
    )
    store = PlanStore(args.plans)
    if any(
        store.path(model.identity(s, t, args.precision)).exists()
        for s, t in coverage.pairs
    ):
        raise FileExistsError("Use a separate folder for multilingual plans")
    with monitor.stage("load"):
        runtime = Runtime.load(
            model.value, model.revision, args.precision, device
        )
        experiment = Experiment(runtime, settings, store, args.reports)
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
    with monitor.stage("centers"):
        paired = experiment.contrasts(args.contrasts)
        if paired is None:
            raise ValueError("Provide semantic contrasts")
        centers = Centers.collect(
            runtime,
            Corpus(args.train_dir),
            TRACK_LANGS,
            args.layers,
            32,
            paired,
        )
    sweep = Sweep(runtime, centers, detector, encoder, args.batch)
    job = Preparation(sweep, coverage, experiment, args.layers)
    job.prepare(Corpus(args.calibration_dir), Corpus(args.selection_dir))


if __name__ == "__main__":
    main()
