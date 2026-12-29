import argparse
import gc
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from time import time_ns

import torch

from steering.answer_model import AnswerModel
from steering.artifacts import CalibratedRoutes, Directions
from steering.competition import Corpus, Model, Submission, Track
from steering.decoder import Precision, Runtime
from steering.deployment import METHOD
from steering.echo_policy import EchoPolicy
from steering.echo_training import EchoBank
from steering.fit_release import Partitions
from steering.language import Detector
from steering.meaning import Encoder
from steering.monitor import Monitor
from steering.parallel import Parallel, Schedule
from steering.portfolio import Prompt


@dataclass(frozen=True)
class System:
    main: Parallel
    folds: tuple[Parallel, ...]
    partition: Partitions

    @classmethod
    def load(
        cls, model: Model, precision: Precision, device: torch.device
    ) -> "System":
        llama = model == Model.LLAMA
        folder = (
            Path(__file__).resolve().parents[1]
            / "components"
            / model.name.lower()
        )
        partition = Partitions.load(folder / "partitions.json")
        directions = Directions.load(
            folder / "directions.safetensors", model, device
        )
        routes = CalibratedRoutes.load(
            folder / "routes.safetensors", model, device
        )
        encoder = Encoder.load(device)
        detector = Detector.load()
        runtime = Runtime.load(model.value, model.revision, precision, device)

        def runner(name: str, held: frozenset[str]) -> Parallel:
            calibration = Precision.FP16
            predictor = AnswerModel.load(
                folder / f"{name}.safetensors", model, calibration, device
            )
            echo = (
                EchoPolicy(
                    EchoBank.load(
                        folder / f"{name}-echo.safetensors",
                        calibration,
                        device,
                    )
                )
                if llama
                else None
            )
            if set(predictor.pairs) != set(routes.evidence):
                raise ValueError("Missing language pairs in calibration")
            if held & predictor.excluded or (
                echo is not None and held & echo.bank.excluded
            ):
                raise ValueError("Validation fold overlaps training data")
            return Parallel(
                runtime,
                directions.profiles,
                encoder,
                detector,
                routes,
                predictor,
                fluency=llama,
                atlas=directions.atlas,
                boundary=llama,
                echo=echo,
            )

        return cls(
            runner("main", frozenset()),
            tuple(
                runner(f"fold{i}", group)
                for i, group in enumerate(partition.held)
            ),
            partition,
        )

    @classmethod
    def generate(cls, runner: Parallel, rows: list[Prompt]) -> list[str]:
        try:
            return runner.generate(rows, 1024).answers
        except torch.cuda.OutOfMemoryError:
            if len(rows) == 1:
                raise
        gc.collect()
        torch.cuda.empty_cache()
        middle = len(rows) // 2
        return cls.generate(runner, rows[:middle]) + cls.generate(
            runner, rows[middle:]
        )

    def answer(self, prompts: list[Prompt]) -> list[str]:
        by_fold: dict[int | None, list[int]] = defaultdict(list)
        for i, q in enumerate(prompts):
            by_fold[self.partition.select(q.text)].append(i)
        answers = [""] * len(prompts)
        for fold, indices in by_fold.items():
            runner = self.main if fold is None else self.folds[fold]
            result = self.generate(runner, [prompts[i] for i in indices])
            for i, text in zip(indices, result, strict=True):
                answers[i] = text
        return answers


@dataclass(frozen=True)
class Entry:
    model: Model
    track: Track
    questions_dir: Path
    out: Path
    precision: Precision
    batch: int

    @classmethod
    def parse(cls, args: Sequence[str] | None = None) -> "Entry":
        parser = argparse.ArgumentParser()
        parser.add_argument(
            "--model",
            type=Model,
            choices=[Model.AYA, Model.LLAMA],
            required=True,
        )
        parser.add_argument(
            "--track", choices=("t1", "t2", "t3"), required=True
        )
        parser.add_argument(
            "--t3-target", choices=("ja", "ru", "de"), default="ja"
        )
        parser.add_argument("--questions-dir", type=Path, required=True)
        parser.add_argument("--out", type=Path, required=True)
        parser.add_argument(
            "--precision",
            type=Precision,
            choices=list(Precision),
            default=Precision.BF16,
        )
        parser.add_argument("--batch", type=int, default=40)
        parsed = parser.parse_args(args)
        if parsed.batch < 1:
            parser.error("--batch must be positive")
        return cls(
            parsed.model,
            Track(parsed.track, parsed.t3_target),
            parsed.questions_dir,
            parsed.out,
            parsed.precision,
            parsed.batch,
        )

    def run(self) -> None:
        pairs = self.track.pairs()
        schedule = Schedule(Corpus(self.questions_dir), pairs)
        if any((self.out / f"{s}_to_{t}.json").exists() for s, t in pairs):
            raise FileExistsError("Use a new output directory")
        log = Monitor(
            self.out.parent / f"{self.out.name}-metrics-{time_ns()}",
            interval=5,
        )
        with log.stage("load"):
            system = System.load(
                self.model, self.precision, torch.device("cuda", 0)
            )
        prompts: dict[tuple[str, str], list[str]] = {
            pair: [] for pair in pairs
        }
        answers: dict[tuple[str, str], list[str]] = {
            pair: [] for pair in pairs
        }
        for i, group in enumerate(schedule.batches(self.batch)):
            with log.stage(f"batch{i:05}"):
                results = system.answer(group)
                for q, text in zip(group, results, strict=True):
                    prompts[q.pair].append(q.text)
                    answers[q.pair].append(text)
        submission = Submission(self.out, self.track, self.model.value, METHOD)
        for s, t in pairs:
            submission.write(s, t, prompts[s, t], answers[s, t])


if __name__ == "__main__":
    Entry.parse().run()
