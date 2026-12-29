import argparse
import json
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import fmean

import torch

from steering.calibration import Plan
from steering.competition import Corpus, Model, Track
from steering.decoder import Precision, Runtime, Tokens
from steering.language import Detector
from steering.meaning import Encoder, Fidelity
from steering.monitor import Monitor
from steering.prefix import Prefix
from steering.quality import Ballot
from steering.selection import Evaluator, Trial
from steering.store import PlanStore


@dataclass(frozen=True)
class ErrorProfile:
    unrelated: int
    incorrect_language: int
    heavy: int
    unrated: int
    repetition: float
    indices: list[int]

    @classmethod
    def measure(
        cls, votes: Sequence[Ballot], answers: Sequence[str]
    ) -> "ErrorProfile":
        if not votes or len(votes) != len(answers):
            raise ValueError("Align ratings and answers first")
        repeats = [Fidelity.repetition(a) for a in answers]
        relevance = [
            b.relevance if b.relevance is not None else 3 for b in votes
        ]
        weak = [i for i, r in enumerate(relevance) if r < 2]
        wrong = [i for i, b in enumerate(votes) if not b.hit]
        repeated = [i for i, r in enumerate(repeats) if r > 0.5]
        clean = [
            i
            for i, b in enumerate(votes)
            if b.hit and b.relevance == b.fluency == 2 and repeats[i] <= 0.5
        ]
        indices: list[int] = []
        for group in (
            sorted(weak, key=relevance.__getitem__),
            sorted(repeated, key=repeats.__getitem__, reverse=True),
            wrong,
            sorted(clean, key=repeats.__getitem__),
        ):
            candidate = next((i for i in group if i not in indices), None)
            if candidate is not None:
                indices.append(candidate)
        for i in range(len(votes)):
            if len(indices) >= 4:
                break
            if i not in indices:
                indices.append(i)
        return cls(
            len(weak),
            len(wrong),
            len(repeated),
            sum(b.relevance is None or b.fluency is None for b in votes),
            fmean(repeats),
            indices,
        )


@dataclass(frozen=True)
class Components:
    plan: Plan | Prefix

    @property
    def prefix(self) -> Prefix:
        p = self.plan if isinstance(self.plan, Prefix) else self.plan.prefix
        if p is None:
            raise ValueError("Missing initial intervention")
        return p

    @property
    def layer(self) -> int:
        return self.prefix.layer

    def last(self) -> Prefix:
        return Prefix(self.layer, 1, self.prefix.vector)

    @contextmanager
    def apply(
        self, runtime: Runtime, batch: Tokens, full: bool
    ) -> Iterator[None]:
        decoder = runtime.decoder
        if full and isinstance(self.plan, Plan):
            with self.plan.intervene(decoder, batch=batch):
                yield
        else:
            prefix = self.prefix if full else self.last()
            with prefix.apply(decoder.layer(prefix.layer).block, batch):
                yield


@dataclass(frozen=True)
class Diagnosis:
    runtime: Runtime
    evaluator: Evaluator
    plans: PlanStore
    model: Model

    @torch.inference_mode()
    def inspect(
        self,
        source: str,
        questions: list[str],
        profile: ErrorProfile,
        limit: int,
    ) -> dict[str, object]:
        target = self.evaluator.target
        key = self.model.identity(source, target, Precision.FP16)
        parts = Components(self.plans.resolve(key, self.runtime.device))
        trial = Trial.prepare(
            self.runtime,
            self.evaluator.encoder,
            [questions[i] for i in profile.indices],
            limit,
        )
        data: dict[str, object] = {
            "layer": parts.layer,
            "limit": limit,
            "errors": asdict(profile),
        }
        for name in ("none", "last", "full"):
            if name == "none":
                replies = trial.reference.answers
            else:
                with parts.apply(self.runtime, trial.prompts, name == "full"):
                    ids = self.runtime.decoder.generate(trial.prompts, limit)
                replies = self.runtime.decode(ids)
            assessment = self.evaluator.assess(trial.reference, replies)
            data[name] = [
                {"index": i, "answer": a, **asdict(r)}
                for i, a, r in zip(
                    profile.indices, replies, assessment, strict=True
                )
            ]
        return data

    def run(
        self, scores: Path, questions: Corpus, root: Path, limit: int
    ) -> None:
        record = json.loads(scores.read_text(encoding="utf-8"))
        if record["model"] != self.model.value or not 1 <= limit <= 1024:
            raise ValueError("Invalid experiment")
        summary: dict[str, object] = {}
        for source, target in Track("t3", self.evaluator.target).pairs():
            name = f"{source}_to_{target}"
            with Monitor(root).stage(name):
                info = record["pairs"][name]
                rows = json.loads(
                    Path(info["path"]).read_text(encoding="utf-8")
                )["results"]
                prompts = questions.lines(source)
                if prompts != [
                    r["original_prompt"] for r in rows
                ] or prompts != [r["input"] for r in rows]:
                    raise ValueError("Questions were changed")
                profile = ErrorProfile.measure(
                    [Ballot(**b) for b in info["ballots"]],
                    [r["output"] for r in rows],
                )
                analysis = self.inspect(source, prompts, profile, limit)
                (root / name / "ablation.json").write_text(
                    json.dumps(analysis, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                summary[name] = asdict(profile)
                print(name, profile, flush=True)
        (root / "errors.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model", required=True, type=Model, choices=[Model.LLAMA, Model.AYA]
    )
    parser.add_argument("--plans", required=True, type=Path)
    parser.add_argument("--scores", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--questions-dir", required=True, type=Path)
    parser.add_argument("--target", default="ja", choices=["ja", "de", "ru"])
    parser.add_argument("--limit", type=int, default=256)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    model: Model = args.model
    device = torch.device("cuda", args.device)
    with Monitor(args.out).stage("setup"):
        runtime = Runtime.load(
            model.value, model.revision, Precision.FP16, device
        )
        evaluator = Evaluator(
            Encoder.load(device), Detector.load(), args.target
        )
        diagnosis = Diagnosis(runtime, evaluator, PlanStore(args.plans), model)
    diagnosis.run(
        args.scores, Corpus(args.questions_dir), args.out, args.limit
    )


if __name__ == "__main__":
    main()
