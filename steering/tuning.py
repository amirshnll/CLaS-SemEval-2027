from dataclasses import asdict, dataclass, replace
from pathlib import Path

import torch

from steering.calibration import Calibrator, Plan
from steering.competition import Corpus
from steering.decoder import Runtime, Tokens
from steering.discovery import Discovery
from steering.experiment import Experiment
from steering.features import Protection
from steering.language import Detector
from steering.meaning import Encoder
from steering.outcomes import Vocabulary
from steering.pooling import ResidualPool
from steering.prefix import Prefix
from steering.ranking import Ranking
from steering.selection import (
    Development,
    Directions,
    Evaluator,
    Grid,
    Search,
    Trial,
)
from steering.store import Identity


@dataclass(frozen=True)
class Windows:
    offset: int
    count: int

    def __post_init__(self) -> None:
        if self.offset < 0 or self.count < 4:
            raise ValueError("Invalid training window")

    @property
    def sizes(self) -> tuple[int, ...]:
        return (16, self.count) if self.count > 16 else (self.count,)

    def take(self, rows: list[str]) -> list[str]:
        start = self.offset
        stop = start + self.count
        if len(rows) < stop:
            raise ValueError("Not enough training rows")
        return rows[start:stop]


@dataclass(frozen=True)
class Trials:
    screen: Trial
    confirm: Trial

    @classmethod
    def load(
        cls, runtime: Runtime, encoder: Encoder, data: Development
    ) -> "Trials":
        return cls(
            Trial.prepare(runtime, encoder, data.screen[:4], 26),
            Trial.prepare(runtime, encoder, data.confirm, 64),
        )


@dataclass(frozen=True)
class Tuning:
    experiment: Experiment
    encoder: Encoder
    detector: Detector
    window: Windows
    layers: tuple[int, ...]
    boundary: bool = False
    budget: int = 56
    finalists: int = 6

    @staticmethod
    def choose(screen: list[Ranking], confirm: list[Ranking]) -> Ranking:
        initial = {r.setting: r.score for r in screen}
        return max(
            confirm,
            key=lambda r: (
                0.8 * r.score + 0.2 * initial[r.setting],
                -r.setting.cost,
            ),
        )

    @staticmethod
    def enable(base: Ranking, controlled: Ranking) -> bool:
        return (
            controlled.score > base.score + 0.01
            and controlled.rate >= base.rate
            and controlled.specificity >= base.specificity
        )

    def directions(
        self,
        left: Tokens,
        right: Tokens,
        paired: tuple[Tokens, Tokens] | None,
        texts: tuple[list[str], list[str]],
    ) -> Directions:
        decoder = self.experiment.runtime.decoder
        indices = list(self.layers)
        source, target = (
            ResidualPool.collect(decoder, b, indices) for b in (left, right)
        )
        protected: dict[int, Protection] = {}
        if paired is not None:
            a, b = (ResidualPool.collect(decoder, b, indices) for b in paired)
            protected = {i: Protection.fit(a[i] - b[i], 4) for i in indices}
        last = {}
        if self.boundary:
            runtime = self.experiment.runtime
            head, tail = (
                ResidualPool.collect(
                    decoder, runtime.encode(lines[:32]), indices, last=True
                )
                for lines in texts
            )
            last = {i: tail[i] - head[i] for i in indices}
        return Directions(source, target, protected, last)

    def calibrate(
        self,
        key: Identity,
        texts: tuple[list[str], list[str]],
        words: Vocabulary,
        paired: tuple[Tokens, Tokens] | None,
        questions: list[str],
        horizon: int,
        initial: Prefix,
    ) -> Plan:
        experiment = self.experiment
        runtime = experiment.runtime
        left, right = (runtime.encode(t[:16]) for t in texts)
        layers = list(
            dict.fromkeys([initial.layer, runtime.decoder.depth * 5 // 8])
        )
        with experiment.stage(key, "discovery"):
            result = Discovery(runtime.decoder, words).find(
                left, right, layers, paired
            )
            experiment.report(
                key,
                "evidence",
                {
                    "selected_layer": result.index,
                    "effects": [asdict(e) for e in result.evidence],
                    "protected_rank": result.protection.basis.size(0),
                },
            )
        with experiment.stage(key, "calibration"):
            fit = Calibrator(runtime.decoder, words, result).fit(
                experiment.batches(questions), horizon, initial
            )
            experiment.report(
                key,
                "calibration",
                {
                    "questions": len(questions),
                    "prefixes": fit.rows,
                    "mean_surrogate_gains": fit.mean_gains,
                },
            )
            return fit.plan

    def gate(
        self,
        key: Identity,
        plan: Plan,
        evaluator: Evaluator,
        trial: Trial,
        base: Ranking,
    ) -> Plan:
        runtime = self.experiment.runtime
        with plan.intervene(runtime.decoder, batch=trial.prompts):
            ids = runtime.decoder.generate(trial.prompts, trial.limit)
        answers = runtime.decode(ids)
        controlled = Ranking(
            base.setting, tuple(evaluator.assess(trial.reference, answers))
        )
        enabled = self.enable(base, controlled)
        self.experiment.report(
            key,
            "continuation",
            {
                "prefix": base.report(),
                "controlled": controlled.report(),
                "enabled": enabled,
            },
        )
        if enabled:
            return plan
        fixed = replace(plan.policy, gain=torch.zeros_like(plan.policy.gain))
        return replace(plan, policy=fixed)

    @torch.inference_mode()
    def prepare(
        self,
        key: Identity,
        train: Path,
        data: Development,
        contrasts: Path | None,
        horizon: int,
        trials: Trials,
    ) -> None:
        experiment = self.experiment
        runtime = experiment.runtime
        evaluator = Evaluator(self.encoder, self.detector, key.target)
        with experiment.stage(key, "directions"):
            a, b = Corpus(train).parallel(
                key.source, key.target, self.window.count + self.window.offset
            )
            texts = (self.window.take(a), self.window.take(b))
            left, right = (runtime.encode(lines, False) for lines in texts)
            paired = experiment.contrasts(contrasts)
            words = Vocabulary.fit(
                left.ids,
                right.ids,
                int(runtime.decoder.model.config.vocab_size),
                list(runtime.tokenizer.all_special_ids),
            )
            directions = self.directions(left, right, paired, texts)
        search = Search(runtime, evaluator, directions, self.budget)
        with experiment.stage(key, "screen"):
            screen = search.rank(
                trials.screen,
                Grid(self.layers, self.window.sizes, self.boundary).settings(),
            )
            experiment.report(
                key, "screen", {"candidates": [r.report() for r in screen]}
            )
        with experiment.stage(key, "confirm"):
            refined = search.refine(trials.confirm, screen, self.finalists)
            best = self.choose(screen, refined)
            experiment.report(
                key,
                "confirm",
                {
                    "selected": best.report(),
                    "finalists": [r.report() for r in refined],
                },
            )
            print(
                key.pair,
                best.setting,
                "development",
                best.rate,
                best.score,
                flush=True,
            )
        plan = self.calibrate(
            key,
            texts,
            words,
            paired,
            data.screen,
            horizon,
            directions.prefix(best.setting),
        )
        with experiment.stage(key, "gate"):
            final = self.gate(key, plan, evaluator, trials.confirm, best)
            experiment.store.save(key, final)
