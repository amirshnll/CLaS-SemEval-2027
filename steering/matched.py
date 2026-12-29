import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import Tensor

from steering.competition import Track
from steering.monitor import Monitor
from steering.paired import Estimate
from steering.quality import Ballot, Quality
from steering.suite import Summary


@dataclass(frozen=True)
class Group:
    votes: dict[str, list[Ballot]]

    def __post_init__(self) -> None:
        lengths = {len(v) for v in self.votes.values()}
        if len(lengths) != 1 or min(lengths) < 2:
            raise ValueError("Align all routes on the same questions")

    @property
    def size(self) -> int:
        return len(next(iter(self.votes.values())))

    @property
    def quality(self) -> Quality:
        return Summary.aggregate(
            [Quality.measure(self.votes[k]) for k in sorted(self.votes)]
        )

    @staticmethod
    def questions(path: Path) -> tuple[str, ...]:
        items = json.loads(path.read_text(encoding="utf-8"))["results"]
        if any(row["question_idx"] != i for i, row in enumerate(items)):
            raise ValueError("Unexpected question order")
        return tuple(row["original_prompt"] for row in items)

    def rescore(self, counts: Tensor) -> Tensor:
        columns = []
        for key in sorted(self.votes):
            values = self.votes[key]
            columns.extend(
                [
                    [float(v.hit) for v in values],
                    [(v.relevance or 0) / 2 for v in values],
                    [float(v.relevance is not None) for v in values],
                    [(v.fluency or 0) / 2 for v in values],
                    [float(v.fluency is not None) for v in values],
                ]
            )
        totals = (counts @ torch.tensor(columns, dtype=torch.float64).T).view(
            len(counts), len(self.votes), 5
        )
        language = (totals[:, :, 0] / self.size).mean(1)
        relevance = (totals[:, :, 1] / totals[:, :, 2].clamp_min(1)).mean(1)
        fluency = (totals[:, :, 3] / totals[:, :, 4].clamp_min(1)).mean(1)
        components = torch.stack((language, relevance, fluency))
        return components.reciprocal().mean(0).reciprocal()


@dataclass(frozen=True)
class Matched:
    first: Group
    second: Group

    def effect(self, resamples: int = 10000, seed: int = 2027) -> Estimate:
        n = self.first.size
        if (
            n != self.second.size
            or self.first.votes.keys() != self.second.votes.keys()
            or resamples < 100
        ):
            raise ValueError("Compare the same routes using aligned questions")
        generator = torch.Generator().manual_seed(seed)
        draws = torch.randint(n, (resamples, n), generator=generator)
        counts = torch.zeros((resamples, n), dtype=torch.float64)
        counts.scatter_add_(1, draws, torch.ones_like(counts))
        deltas = (
            (self.second.rescore(counts) - self.first.rescore(counts))
            .sort()
            .values
        )
        k = resamples // 40
        return Estimate(
            self.second.quality.overall - self.first.quality.overall,
            float(deltas[k]),
            float(deltas[-k - 1]),
        )

    @classmethod
    def read(cls, first: Path, second: Path, target: str) -> "Matched":
        records = [
            json.loads(path.read_text(encoding="utf-8"))
            for path in (first, second)
        ]
        for field in ("model", "judge", "revision", "precision"):
            if records[0][field] != records[1][field]:
                raise ValueError("Different evaluation settings")
        old: dict[str, list[Ballot]] = {}
        new: dict[str, list[Ballot]] = {}
        for s, t in Track("t3", target).pairs():
            key = f"{s}_to_{t}"
            a, b = [data["pairs"][key] for data in records]
            prompts = Group.questions(Path(a["path"]))
            if (
                prompts != Group.questions(Path(b["path"]))
                or len(prompts) != len(a["ballots"])
                or len(prompts) != len(b["ballots"])
            ):
                raise ValueError(
                    f"Different or incomplete questions for {key}"
                )
            old[key] = [Ballot(**row) for row in a["ballots"]]
            new[key] = [Ballot(**row) for row in b["ballots"]]
        return cls(Group(old), Group(new))

    def report(self) -> dict[str, object]:
        return {
            "questions": self.first.size,
            "pairs": len(self.first.votes),
            "baseline": asdict(self.first.quality),
            "candidate": asdict(self.second.quality),
            "change": asdict(self.effect()),
            "by_pair": {
                key: Quality.measure(self.second.votes[key]).overall
                - Quality.measure(self.first.votes[key]).overall
                for key in sorted(self.first.votes)
            },
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--original", required=True, type=Path)
    parser.add_argument("--routed", required=True, type=Path)
    parser.add_argument("--diffmean", required=True, type=Path)
    parser.add_argument("--lape", required=True, type=Path)
    parser.add_argument("--target", default="ja", choices=["ja", "de", "ru"])
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    with Monitor(args.out).stage("paired"):
        comparisons = {}
        for method, path in (
            ("original", args.original),
            ("diffmean", args.diffmean),
            ("lape", args.lape),
        ):
            result = Matched.read(path, args.routed, args.target).report()
            comparisons[method] = result
            print(method, result["change"], flush=True)
        (args.out / "comparisons.json").write_text(
            json.dumps(comparisons, indent=2, allow_nan=False),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
