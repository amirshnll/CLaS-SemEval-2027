import argparse
import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory
from time import time_ns

import torch

from evaluate import harmonic
from steering.assessment import Ratings
from steering.competition import Corpus, Model, Track
from steering.coverage import Coverage
from steering.decoder import Precision, Runtime
from steering.judge import Judge
from steering.language import Detector, LanguageAudit, LanguageScore
from steering.monitor import Monitor
from steering.quality import Ballot, Quality

Pair = tuple[str, str]


@dataclass(frozen=True)
class Suite:
    name: str
    destination: str

    def pairs(self) -> list[Pair]:
        if self.name == "all":
            return Coverage(self.destination).pairs
        return Track(self.name, self.destination).pairs()


@dataclass(frozen=True)
class Summary:
    suite: Suite
    results: Mapping[Pair, Quality]

    @staticmethod
    def aggregate(items: Sequence[Quality]) -> Quality:
        if not items:
            raise ValueError("Empty evaluation")
        a = fmean(i.language for i in items)
        b = fmean(i.relevance for i in items)
        c = fmean(i.fluency for i in items)
        missing = (
            sum(i.missing[0] for i in items),
            sum(i.missing[1] for i in items),
        )
        return Quality(a, b, c, float(harmonic(a, b, c)), missing)

    def report(self) -> dict[str, Quality]:
        if self.results.keys() != set(self.suite.pairs()):
            raise ValueError(
                "The evaluated pairs do not match the requested suite"
            )
        names = (
            ["t1", "t2", "t3", "all"]
            if self.suite.name == "all"
            else [self.suite.name]
        )
        return {
            name: self.aggregate(
                [
                    self.results[p]
                    for p in Suite(name, self.suite.destination).pairs()
                ]
            )
            for name in names
        }


@dataclass(frozen=True)
class Ledger:
    root: Path
    model: Model
    batch: int
    budget: int

    def directory(self, path: Path) -> Path:
        stamp = (
            self.model.value,
            self.model.revision,
            Judge.repository,
            Judge.revision,
            Precision.FP16,
            self.batch,
            self.budget,
        )
        key = hashlib.sha256(
            json.dumps(stamp).encode() + path.read_bytes()
        ).hexdigest()
        return self.root / path.stem / key

    def review(
        self, path: Path, labels: LanguageScore, judge: Judge
    ) -> list[Ballot]:
        dest = self.directory(path)
        if dest.exists():
            return Ratings.read(dest / "ratings.jsonl", labels)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=dest.parent) as tmp:
            stage = Path(tmp) / "review"
            stage.mkdir()
            info = {
                "path": str(path),
                "judge": Judge.repository,
                "revision": Judge.revision,
                "precision": Precision.FP16,
                "batch": self.batch,
                "budget": self.budget,
            }
            (stage / "input.json").write_text(
                json.dumps(info, indent=2), encoding="utf-8"
            )
            output = stage / "ratings.jsonl"
            judge.run(path, output)
            votes = Ratings.read(output, labels)
            if dest != self.directory(path):
                raise ValueError("Answers changed during review")
            stage.rename(dest)
        return votes


@dataclass(frozen=True)
class ScoreBook:
    audit: LanguageAudit
    judge: Judge
    ledger: Ledger
    questions: int

    def evaluate(self, suite: Suite, answers: Path, out: Path) -> None:
        totals: dict[Pair, Quality] = {}
        rows: dict[str, dict[str, object]] = {}
        pairs = suite.pairs()
        for i, (s, t) in enumerate(pairs, 1):
            name = f"{s}_to_{t}"
            path = answers / (name + ".json")
            with Monitor(out).stage(name):
                labels = self.audit.score(path)
                if (labels.model, labels.source, labels.target) != (
                    self.ledger.model.value,
                    s,
                    t,
                ) or len(labels.detected) != self.questions:
                    raise ValueError(
                        "Unexpected model, languages "
                        f"or answer count in {path}"
                    )
                votes = self.ledger.review(path, labels, self.judge)
                quality = Quality.measure(votes)
                totals[s, t] = quality
                entry: dict[str, object] = {
                    "path": str(path),
                    "labels": labels.detected,
                    "quality": asdict(quality),
                    "ballots": [asdict(v) for v in votes],
                    "ratings": str(
                        self.ledger.directory(path) / "ratings.jsonl"
                    ),
                }
                rows[name] = entry
                (out / name / "score.json").write_text(
                    json.dumps(entry, indent=2), encoding="utf-8"
                )
                print(i, len(pairs), name, quality, flush=True)
        scores = Summary(suite, totals).report()
        result = {
            "model": self.ledger.model.value,
            "judge": Judge.repository,
            "revision": Judge.revision,
            "precision": Precision.FP16,
            "tracks": {k: asdict(v) for k, v in scores.items()},
            "pairs": rows,
        }
        (out / "scores.json").write_text(
            json.dumps(result, indent=2, allow_nan=False), encoding="utf-8"
        )
        print(scores, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model", required=True, type=Model, choices=[Model.LLAMA, Model.AYA]
    )
    parser.add_argument("--answers", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--questions-dir", type=Path, required=True)
    parser.add_argument("--questions", type=int, default=70)
    parser.add_argument(
        "--track", choices=["t1", "t2", "t3", "all"], required=True
    )
    parser.add_argument(
        "--t3-target", default="ja", choices=["ja", "de", "ru"]
    )
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--budget", type=int, default=18500)
    args = parser.parse_args()
    suite = Suite(args.track, args.t3_target)
    root = args.out / str(time_ns())
    with Monitor(root).stage("setup"):
        audit = LanguageAudit(Corpus(args.questions_dir), Detector.load())
        ledger = Ledger(args.cache, args.model, args.batch, args.budget)
        runtime = Runtime.load(
            Judge.repository,
            Judge.revision,
            Precision.FP16,
            torch.device("cuda", args.device),
        )
        book = ScoreBook(
            audit,
            Judge(runtime, args.batch, args.budget),
            ledger,
            args.questions,
        )
    book.evaluate(suite, args.answers, root)


if __name__ == "__main__":
    main()
