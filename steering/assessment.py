import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from steering.competition import Corpus
from steering.language import Detector, LanguageAudit, LanguageScore
from steering.monitor import Monitor
from steering.paired import Comparison, Estimate
from steering.quality import Ballot, Quality


class Ratings:
    @staticmethod
    def read(path: Path, score: LanguageScore) -> list[Ballot]:
        labels = score.detected
        values: dict[tuple[int, str], int | None] = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            item = json.loads(line)
            index, metric, value = item["index"], item["metric"], item["value"]
            if (
                not isinstance(index, int)
                or not 0 <= index < len(labels)
                or metric not in {"or", "lq"}
                or (index, metric) in values
            ):
                raise ValueError(f"Unexpected or duplicate rating in {path}")
            values[index, metric] = value
        if not labels or len(values) != 2 * len(labels):
            raise ValueError(f"Missing judge responses in {path}")
        return [
            Ballot(label == score.target, values[i, "or"], values[i, "lq"])
            for i, label in enumerate(labels)
        ]


@dataclass(frozen=True)
class Difference:
    baseline: Quality
    proposed: Quality
    language: Comparison
    overall: Estimate


@dataclass(frozen=True)
class ExperimentScore:
    model: str
    source: str
    target: str
    ballots: list[Ballot]

    @classmethod
    def read(cls, folder: Path, audit: LanguageAudit) -> "ExperimentScore":
        info = json.loads((folder / "input.json").read_text(encoding="utf-8"))
        labels = audit.score(Path(info["path"]))
        ballots = Ratings.read(folder / "ratings.jsonl", labels)
        return cls(labels.model, labels.source, labels.target, ballots)

    def compare(self, other: "ExperimentScore") -> Difference:
        if (self.model, self.source, self.target) != (
            other.model,
            other.source,
            other.target,
        ):
            raise ValueError("Compare the same model and language pair")
        before = [r.hit for r in self.ballots]
        after = [r.hit for r in other.ballots]
        return Difference(
            Quality.measure(self.ballots),
            Quality.measure(other.ballots),
            Comparison.language(before, after),
            Quality.effect(self.ballots, other.ballots),
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions-dir", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with Monitor(args.out).stage("assessment"):
        source = json.loads(
            (args.baseline / "input.json").read_text(encoding="utf-8")
        )
        proposed = json.loads(
            (args.candidate / "input.json").read_text(encoding="utf-8")
        )
        if any(
            source[k] != proposed[k]
            for k in ("judge", "revision", "precision")
        ):
            raise ValueError("Incompatible judge configurations")
        audit = LanguageAudit(Corpus(args.questions_dir), Detector.load())
        baseline = ExperimentScore.read(args.baseline, audit)
        candidate = ExperimentScore.read(args.candidate, audit)
        difference = baseline.compare(candidate)
        report = {
            "model": baseline.model,
            "source": baseline.source,
            "target": baseline.target,
            "reference": source,
            "candidate": proposed,
            **asdict(difference),
        }
        (args.out / "assessment.json").write_text(
            json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
