import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from time import time_ns

import torch

from steering.answer_model import AnswerModel, AnswerSample
from steering.channels import Atlas
from steering.competition import Model, Submission, Track
from steering.decoder import Precision, Runtime
from steering.echo_policy import EchoPolicy
from steering.echo_training import EchoBank
from steering.language import Detector
from steering.meaning import Encoder
from steering.moments import Profiles
from steering.monitor import Monitor
from steering.parallel import Parallel, Schedule
from steering.portfolio import Portfolio
from steering.sharing import KnowledgeTransfer

METHOD = "Adaptive Activation Steering"


@dataclass(frozen=True)
class Deployment:
    runner: Parallel

    def publish(
        self,
        schedule: Schedule,
        track: Track,
        out: Path,
        reports: Path,
        batch: int,
        limit: int,
    ) -> None:
        submission = Submission(
            out, track, self.runner.portfolio.model.value, METHOD
        )
        monitor = Monitor(reports)
        questions: dict[tuple[str, str], list[str]] = {
            pair: [] for pair in schedule.pairs
        }
        answers: dict[tuple[str, str], list[str]] = {
            pair: [] for pair in schedule.pairs
        }
        if any((out / f"{s}_to_{t}.json").exists() for s, t in schedule.pairs):
            raise FileExistsError("Use a new folder for the adaptive run")
        for i, group in enumerate(schedule.batches(batch)):
            stage = f"batch{i:05}"
            with monitor.stage(stage):
                response = self.runner.generate(group, limit)
                for q, text in zip(group, response.answers, strict=True):
                    questions[q.pair].append(q.text)
                    answers[q.pair].append(text)
                (reports / stage / "decisions.json").write_text(
                    json.dumps(response.traces, allow_nan=False),
                    encoding="utf-8",
                )
                if response.work is not None:
                    (reports / stage / "encoding.json").write_text(
                        json.dumps(asdict(response.work)), encoding="utf-8"
                    )
        for s, t in schedule.pairs:
            submission.write(s, t, questions[s, t], answers[s, t])

    @classmethod
    def run(
        cls,
        folder: Path,
        model: Model,
        precision: Precision,
        device: torch.device,
        schedule: Schedule,
        track: Track,
        out: Path,
        reports: Path,
        batch: int,
        limit: int,
        *,
        fluency: bool = False,
        self_correcting: bool = False,
        boundary: bool = False,
        echo_path: Path | None = None,
    ) -> None:
        root = reports / f"adaptive_{time_ns()}"
        with Monitor(root).stage("load"):
            profiles = Profiles.load(
                folder / "profiles.safetensors", model, precision, device
            )
            predictor = AnswerModel.load(
                folder / "answer.safetensors", model, precision, device
            )
            encoder = Encoder.load(device)
            base = Portfolio.load(
                model,
                precision,
                folder / "routes.json",
                folder / "probes",
                encoder,
            )
            if set(schedule.pairs) - set(base.evidence).intersection(
                predictor.pairs
            ):
                raise ValueError(
                    "Bundle does not cover the requested language pairs"
                )
            transfer = KnowledgeTransfer.fit(base, profiles)
            echo = (
                EchoPolicy(EchoBank.load(echo_path, precision, device))
                if echo_path is not None
                else None
            )
            settings = {
                "model": model.value,
                "precision": precision.value,
                "revision": model.revision,
                "track": asdict(track),
                "batch": batch,
                "limit": limit,
                "fluency": fluency,
                "self_correcting": self_correcting,
                "llama_boundary": boundary,
                "echo": {
                    "target": echo.bank.target,
                    "layer": echo.layer,
                    "strength": echo.strength,
                    "answers": echo.bank.answers,
                    "matches": echo.bank.matches,
                }
                if echo is not None
                else None,
                "recovery": asdict(Parallel.policy(model, fluency)),
                "links": {
                    f"{s}_to_{t}": asdict(link)
                    for (s, t), link in transfer.links.items()
                },
            }
            (root / "run.json").write_text(
                json.dumps(settings, allow_nan=False), encoding="utf-8"
            )
            rt = Runtime.load(model.value, model.revision, precision, device)
            runner = Parallel(
                rt,
                profiles,
                encoder,
                Detector.load(),
                transfer.confirmed(base, folder / "routes.json"),
                predictor,
                fluency=fluency,
                atlas=Atlas.rank(profiles, 64) if self_correcting else None,
                boundary=boundary,
                echo=echo,
            )
        cls(runner).publish(schedule, track, out, root, batch, limit)


@dataclass(frozen=True)
class Preparation:
    model: Model
    precision: Precision
    profiles: Path
    routes: Path
    probes: Path
    scores: Path
    answers: Path
    count: int
    out: Path

    def run(self) -> None:
        if self.count < 1:
            raise ValueError("Provide the number of training questions")
        self.out.mkdir(parents=True, exist_ok=False)
        with Monitor(self.out).stage("training"):
            device = torch.device("cpu")
            encoder = Encoder.load(device)
            profiles = Profiles.load(
                self.profiles, self.model, self.precision, device
            )
            portfolio = Portfolio.load(
                self.model, self.precision, self.routes, self.probes, encoder
            )
            samples = AnswerSample.read(
                self.model,
                self.precision,
                self.scores,
                self.answers,
                range(self.count),
            )
            predictor = AnswerModel.fit(
                self.model, self.precision, samples, encoder
            )
            if set(portfolio.evidence) != set(predictor.pairs):
                raise ValueError("Inconsistent calibration coverage")
            atlas = Atlas.rank(profiles, 64)
            predictor.save(self.out / "answer.safetensors")
            profiles.save(
                self.out / "profiles.safetensors", self.model, self.precision
            )
            data = json.loads(self.routes.read_text(encoding="utf-8"))
            data["precision"] = self.precision.value
            (self.out / "routes.json").write_text(
                json.dumps(data, allow_nan=False), encoding="utf-8"
            )
            (self.out / "neurons.json").write_text(
                json.dumps(asdict(atlas), allow_nan=False), encoding="utf-8"
            )
            probes = self.out / "probes"
            probes.mkdir()
            for code in portfolio.examples:
                name = f"{code}.txt"
                (probes / name).write_bytes((self.probes / name).read_bytes())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model", type=Model, choices=[Model.AYA, Model.LLAMA], required=True
    )
    parser.add_argument("--precision", type=Precision, default=Precision.BF16)
    for name in ("profiles", "routes", "probes", "scores", "answers", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--count", type=int, required=True)
    Preparation(**vars(parser.parse_args())).run()


if __name__ == "__main__":
    main()
