import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import fmean

import torch

from steering.decoder import Runtime
from steering.monitor import Monitor
from steering.ranking import Assessment
from steering.selection import Evaluator, Trial
from steering.store import Identity, PlanStore


@dataclass(frozen=True)
class Review:
    name: str
    rows: tuple[Assessment, ...]

    @property
    def rate(self) -> float:
        return fmean(r.hit for r in self.rows)

    @property
    def matched(self) -> float:
        return fmean(r.fidelity.margin > 0 for r in self.rows)

    @property
    def repetition(self) -> float:
        return fmean(r.fidelity.repetition_rate for r in self.rows)

    @property
    def score(self) -> float:
        return fmean(r.fidelity.value * r.hit for r in self.rows)

    def report(self) -> dict[str, object]:
        return asdict(self) | {
            "rate": self.rate,
            "matched": self.matched,
            "score": self.score,
            "repetition": self.repetition,
        }


@dataclass(frozen=True)
class Challenger:
    runtime: Runtime
    evaluator: Evaluator
    trial: Trial

    @staticmethod
    def choose(results: Sequence[Review]) -> Review:
        if (
            not results
            or not results[0].rows
            or len({len(r.rows) for r in results}) != 1
            or len({r.name for r in results}) != len(results)
        ):
            raise ValueError("Compare distinct plans on the same questions")
        incumbent = results[0]
        safe = [
            r
            for r in results
            if r.rate >= incumbent.rate
            and r.matched >= incumbent.matched - 0.05
            and r.repetition <= incumbent.repetition + 0.03
        ]
        return max(safe, key=lambda r: r.score)

    @torch.inference_mode()
    def compare(
        self,
        key: Identity,
        paths: Sequence[Path],
        destination: PlanStore,
        root: Path,
    ) -> Review:
        if self.evaluator.target != key.target or destination.root in paths:
            raise ValueError(
                "Provide the matching target and a separate output store"
            )
        trial = self.trial
        results = []
        monitor = Monitor(root / key.pair)
        for i, path in enumerate(paths):
            with monitor.stage(f"candidate_{i}"):
                plan = PlanStore(path).load(key, self.runtime.device)
                decoder = self.runtime.decoder
                with plan.intervene(decoder, batch=trial.prompts):
                    ids = decoder.generate(trial.prompts, trial.limit)
                answers = self.runtime.decode(ids)
                rows = self.evaluator.assess(trial.reference, answers)
                results.append(Review(str(path), tuple(rows)))
        selected = self.choose(results)
        destination.save(
            key, PlanStore(Path(selected.name)).load(key, self.runtime.device)
        )
        report = {
            "selected": selected.name,
            "horizon": trial.limit,
            "candidates": [r.report() for r in results],
        }
        (root / key.pair / "comparison.json").write_text(
            json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
        )
        return selected
