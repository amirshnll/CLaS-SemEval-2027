import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import torch

from clas.languages import HIGH, TRACK_LANGS
from steering.answer_model import AnswerModel, AnswerSample
from steering.artifacts import CalibratedRoutes, Directions
from steering.channels import Atlas
from steering.competition import Corpus, Model
from steering.decoder import Precision, Runtime
from steering.echo_training import EchoTraining
from steering.expansion import Expansion
from steering.language import Detector
from steering.meaning import Encoder
from steering.moments import Profiles
from steering.monitor import Monitor
from steering.portfolio import Portfolio
from steering.response_effect import Observation
from steering.sharing import KnowledgeTransfer


@dataclass(frozen=True)
class Partitions:
    held: tuple[frozenset[str], ...]

    @classmethod
    def from_questions(
        cls, corpus: Corpus, codes: tuple[str, ...]
    ) -> "Partitions":
        groups: list[set[str]] = [set() for _ in range(4)]
        for code in codes:
            lines = corpus.lines(code)
            if len(lines) < 40:
                raise ValueError("Missing calibration questions")
            for i, text in enumerate(lines[:40]):
                groups[i // 10].add(Observation.fingerprint(text))
        if sum(map(len, groups)) != len(set().union(*groups)):
            raise ValueError("Conflicting question translations")
        return cls(tuple(map(frozenset, groups)))

    def select(self, text: str) -> int | None:
        key = Observation.fingerprint(text)
        return next(
            (i for i, held in enumerate(self.held) if key in held), None
        )

    def save(self, path: Path) -> None:
        path.write_text(
            json.dumps([sorted(b) for b in self.held]), encoding="utf-8"
        )

    @classmethod
    def load(cls, path: Path) -> "Partitions":
        groups = json.loads(path.read_text(encoding="utf-8"))
        return cls(tuple(map(frozenset, groups)))


@dataclass(frozen=True)
class Calibration:
    model: Model
    bundle: Path
    scores: Path
    answers: Path
    questions: Path
    out: Path
    reports: Path
    device: int = 0

    def run(self) -> None:
        pr = Precision.FP16
        cpu = torch.device("cpu")
        monitor = Monitor(self.reports)
        self.out.mkdir(parents=True, exist_ok=True)
        corpus = Corpus(self.questions)
        with monitor.stage("routes"):
            splits = Partitions.from_questions(corpus, tuple(TRACK_LANGS))
            splits.save(self.out / "partitions.json")
            enc = Encoder.load(cpu)
            profiles = Profiles.load(
                self.bundle / "profiles.safetensors", self.model, pr, cpu
            )
            atlas = Atlas.rank(profiles, 64)
            routes = self.bundle / "routes.json"
            base = Portfolio.load(
                self.model, pr, routes, self.bundle / "probes", enc
            )
            verified = KnowledgeTransfer.fit(base, profiles).confirmed(
                base, routes
            )
            layers = {o.layer for o in base.options}
            if self.model == Model.LLAMA:
                layers.update({16, 18})
            Directions(profiles, atlas).save(
                self.out / "directions.safetensors",
                self.model,
                tuple(sorted(layers)),
            )
            CalibratedRoutes.save(self.out / "routes.safetensors", verified)
        with monitor.stage("prediction"):
            samples = AnswerSample.read(
                self.model, pr, self.scores, self.answers, range(40)
            )
            pool = [
                (Observation.fingerprint(s.prompt.text), s) for s in samples
            ]
            allowed: frozenset[str] = frozenset().union(*splits.held)
            if any(k not in allowed for k, _ in pool):
                raise ValueError(
                    "Mismatch between scores and calibration questions"
                )
            groups = {f"fold{i}": g for i, g in enumerate(splits.held)}
            groups["main"] = frozenset()
            for name, holdout in groups.items():
                sample = [s for k, s in pool if k not in holdout]
                predictor = Expansion.extend(
                    AnswerModel.fit(self.model, pr, sample, enc)
                )
                if set(predictor.pairs) != set(
                    base.evidence
                ) or holdout.intersection(predictor.excluded):
                    raise ValueError("Unexpected calibration coverage")
                predictor.save(self.out / f"{name}.safetensors")
                print(name, len(sample), len(predictor.pairs), flush=True)
        if self.model == Model.LLAMA:
            with monitor.stage("repetition"):
                rt = Runtime.load(
                    self.model.value,
                    self.model.revision,
                    pr,
                    torch.device("cuda", self.device),
                )
                trainer = EchoTraining(rt, Detector.load(), pr, "sw")
                for name, holdout in groups.items():
                    echo = trainer.fit(
                        self.answers, corpus, HIGH, 40, batch=6, held=holdout
                    )
                    if holdout.intersection(echo.excluded):
                        raise ValueError(
                            "Echo training overlaps the validation fold"
                        )
                    echo.save(self.out / f"{name}-echo.safetensors")
                    print(name, echo.answers, echo.matches, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model", type=Model, choices=[Model.LLAMA, Model.AYA], required=True
    )
    for key in ("bundle", "scores", "answers", "questions", "out", "reports"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--device", type=int, default=0)
    Calibration(**vars(parser.parse_args())).run()


if __name__ == "__main__":
    main()
