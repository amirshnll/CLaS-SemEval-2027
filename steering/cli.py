import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import torch

from steering.competition import Corpus, Model, Track
from steering.decoder import Precision, Runtime
from steering.deployment import Deployment
from steering.experiment import Experiment, Settings
from steering.language import Detector
from steering.meaning import Encoder
from steering.monitor import Monitor
from steering.parallel import Schedule
from steering.policy import Action
from steering.selection import Development
from steering.store import PlanStore
from steering.tuning import Trials, Tuning, Windows


@dataclass(frozen=True)
class Command:
    mode: str
    model: Model
    track: str
    t3_target: str
    source: str | None
    target: str | None
    device: int
    precision: Precision
    batch: int
    reports: Path
    plans: Path
    shard: int
    shards: int
    train_dir: Path = Path("data/train")
    calibration_dir: Path = Path("data/calibration")
    contrasts: Path | None = Path("contrasts.tsv")
    selection_dir: Path | None = None
    offset: int = 0
    boundary: bool = False
    samples: int = 16
    questions: int = 8
    horizon: int = 16
    layers: list[int] | None = None
    questions_dir: Path = Path("data/validation")
    out: Path = Path("outputs")
    limit: int = 1024
    action: str | None = None
    adaptive_dir: Path | None = None
    llama_fluency: bool = False
    self_correcting: bool = False
    llama_boundary: bool = False
    llama_echo: Path | None = None

    @classmethod
    def parse(cls, args: Sequence[str] | None = None) -> "Command":
        parser = argparse.ArgumentParser()
        modes = parser.add_subparsers(dest="mode", required=True)
        for mode in ("prepare", "generate"):
            sub = modes.add_parser(mode)
            sub.add_argument(
                "--model", required=True, type=Model, choices=list(Model)
            )
            sub.add_argument(
                "--track", required=True, choices=["t1", "t2", "t3"]
            )
            sub.add_argument(
                "--t3-target", default="ja", choices=["ja", "de", "ru"]
            )
            sub.add_argument("--source")
            sub.add_argument("--target")
            sub.add_argument("--device", type=int, default=0)
            sub.add_argument(
                "--precision",
                type=Precision,
                choices=list(Precision),
                default=Precision.BF16,
            )
            sub.add_argument("--batch", type=int, default=2)
            sub.add_argument("--reports", type=Path, default=Path("reports"))
            sub.add_argument("--plans", type=Path, default=Path("plans"))
            sub.add_argument("--shard", type=int, default=0)
            sub.add_argument("--shards", type=int, default=1)
            if mode == "prepare":
                sub.add_argument(
                    "--train-dir", type=Path, default=Path("data/train")
                )
                sub.add_argument(
                    "--calibration-dir",
                    type=Path,
                    required=True,
                    help=(
                        "Development questions only, "
                        "one file per source language"
                    ),
                )
                sub.add_argument(
                    "--contrasts", type=Path, default=Path("contrasts.tsv")
                )
                sub.add_argument(
                    "--no-protection",
                    dest="contrasts",
                    action="store_const",
                    const=None,
                )
                sub.add_argument(
                    "--selection-dir",
                    type=Path,
                    help=(
                        "Use independent development "
                        "questions for semantic selection"
                    ),
                )
                sub.add_argument("--offset", type=int, default=0)
                sub.add_argument(
                    "--boundary",
                    action="store_true",
                    help=(
                        "Include language contrasts at the assistant boundary"
                    ),
                )
                sub.add_argument("--samples", type=int, default=16)
                sub.add_argument("--questions", type=int, default=8)
                sub.add_argument("--horizon", type=int, default=16)
                sub.add_argument("--layers", nargs="+", type=int)
            else:
                sub.add_argument("--questions-dir", type=Path, required=True)
                sub.add_argument("--adaptive-dir", type=Path)
                sub.add_argument(
                    "--llama-echo",
                    type=Path,
                    metavar="BANK",
                    help=(
                        "Apply a learned repetition contrast for "
                        "its target language with --llama-boundary"
                    ),
                )
                sub.add_argument(
                    "--llama-boundary",
                    action="store_true",
                    help=(
                        "Check uncertain openings and steer from the "
                        "assistant header with "
                        "--llama-fluency and --self-correcting"
                    ),
                )
                sub.add_argument(
                    "--self-correcting",
                    action="store_true",
                    help=(
                        "Use passage feedback, selective "
                        "neurons and joint forecast scoring"
                    ),
                )
                sub.add_argument(
                    "--llama-fluency",
                    action=argparse.BooleanOptionalAction,
                    default=False,
                    help=(
                        "Reduce sustained steering and interrupt "
                        "short cycles in adaptive Llama runs"
                    ),
                )
                sub.add_argument("--out", type=Path, required=True)
                sub.add_argument("--limit", type=int, default=1024)
                sub.add_argument(
                    "--action",
                    choices=[action.name.lower() for action in Action],
                )
        return cls(**vars(parser.parse_args(args)))

    def pairs(self) -> list[tuple[str, str]]:
        pairs = Track(self.track, self.t3_target).partition(
            self.shard, self.shards
        )
        matches = [
            (s, t)
            for s, t in pairs
            if self.source in (None, s) and self.target in (None, t)
        ]
        if not matches:
            raise ValueError("No matching language pairs in this shard")
        return matches

    def run(self) -> None:
        settings = Settings(
            self.model,
            self.precision,
            Track(self.track, self.t3_target),
            self.batch,
        )
        settings.validate_limit(self.limit)
        if self.llama_echo is not None and not self.llama_boundary:
            raise ValueError("Llama echo control requires --llama-boundary")
        if self.llama_boundary and not (
            self.llama_fluency
            and self.self_correcting
            and self.model == Model.LLAMA
            and self.adaptive_dir is not None
        ):
            raise ValueError(
                "Llama boundary steering requires --adaptive-dir, "
                "--llama-fluency and --self-correcting"
            )
        if self.self_correcting and self.adaptive_dir is None:
            raise ValueError("Self-correction requires an adaptive bundle")
        if self.llama_fluency and (
            self.model != Model.LLAMA or self.adaptive_dir is None
        ):
            raise ValueError(
                "Llama fluency control requires an adaptive Llama bundle"
            )
        if self.adaptive_dir is not None:
            if self.action is not None or self.mode != "generate":
                raise ValueError(
                    "An adaptive bundle cannot override the steering action"
                )
            Deployment.run(
                self.adaptive_dir,
                self.model,
                self.precision,
                torch.device("cuda", self.device),
                Schedule(Corpus(self.questions_dir), self.pairs()),
                Track(self.track, self.t3_target),
                self.out,
                self.reports,
                self.batch,
                self.limit,
                fluency=self.llama_fluency,
                self_correcting=self.self_correcting,
                boundary=self.llama_boundary,
                echo_path=self.llama_echo,
            )
            return
        keys = [
            self.model.identity(s, t, self.precision) for s, t in self.pairs()
        ]
        store = PlanStore(self.plans)
        if self.mode == "generate":
            missing = [
                store.path(k) for k in keys if not store.path(k).is_file()
            ]
            if missing:
                raise FileNotFoundError(
                    f"Prepare {len(missing)} missing plans "
                    f"first, starting with {missing[0]}"
                )
        elif self.samples < 4 or self.questions < 2 or self.horizon < 2:
            raise ValueError(
                "Need four aligned texts, two calibration "
                "prompts and a horizon of at least two"
            )
        if (self.offset or self.boundary) and self.selection_dir is None:
            raise ValueError(
                "Training offsets and boundary "
                "contrasts require semantic selection"
            )
        now = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        root = self.reports / f"{now}_{self.mode}_gpu{self.device}"
        root.mkdir(parents=True)
        print(f"Reports: {root}", flush=True)
        details = asdict(self) | {
            "revision": self.model.revision,
            "pairs": len(keys),
        }
        (root / "run.json").write_text(
            json.dumps(details, default=str, indent=2), encoding="utf-8"
        )
        device = torch.device("cuda", self.device)
        with Monitor(root).stage("model_load"):
            runtime = Runtime.load(
                self.model.value, self.model.revision, self.precision, device
            )
        experiment = Experiment(runtime, settings, store, root)
        layers = self.layers or [
            runtime.decoder.depth * i // 8 for i in (2, 4, 5, 6)
        ]
        tuner: Tuning | None = None
        previous = ""
        if self.selection_dir is not None:
            with Monitor(root).stage("evaluation_models"):
                tuner = Tuning(
                    experiment,
                    Encoder.load(device),
                    Detector.load(),
                    Windows(self.offset, self.samples),
                    tuple(layers),
                    boundary=self.boundary,
                )
        for i, key in enumerate(keys, 1):
            print(f"{i}/{len(keys)} {key.pair}", flush=True)
            if tuner is not None and self.selection_dir is not None:
                if key.source != previous:
                    with Monitor(root / key.pair).stage("reference"):
                        data = Development(
                            Corpus(self.calibration_dir).lines(key.source)[
                                : self.questions
                            ],
                            Corpus(self.selection_dir).lines(key.source),
                        )
                        trials = Trials.load(runtime, tuner.encoder, data)
                        previous = key.source
                tuner.prepare(
                    key,
                    self.train_dir,
                    data,
                    self.contrasts,
                    self.horizon,
                    trials,
                )
            elif self.mode == "prepare":
                experiment.prepare(
                    key,
                    self.train_dir,
                    self.calibration_dir,
                    self.contrasts,
                    self.samples,
                    self.questions,
                    self.horizon,
                    layers,
                )
            else:
                action = Action[self.action.upper()] if self.action else None
                experiment.generate(
                    key, self.questions_dir, self.out, self.limit, action
                )
