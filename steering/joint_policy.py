import re
from dataclasses import astuple, dataclass
from math import isfinite

import torch
from torch import Tensor
from torch.nn.functional import normalize

from steering.adaptive import Option


@dataclass(frozen=True)
class Outcome:
    relevance: float
    fluency: float
    meaning: float
    compliance: float
    repetition: float

    def __post_init__(self) -> None:
        if not -1 <= self.meaning <= 1 or not all(
            0 <= v <= 1
            for v in (
                self.relevance,
                self.fluency,
                self.compliance,
                self.repetition,
            )
        ):
            raise ValueError("Invalid joint outcome")

    @property
    def quality(self) -> float:
        metrics = (self.relevance, self.fluency, self.compliance)
        harmonic = 3.0 / sum(1.0 / max(v, 1e-6) for v in metrics)
        return harmonic * max(0.0, self.meaning)

    @property
    def utility(self) -> float:
        return self.quality * (1.0 - self.repetition)

    def preserves(self, baseline: "Outcome") -> bool:
        return (
            self.meaning >= baseline.meaning - 0.02
            and self.compliance >= baseline.compliance - 0.05
        )

    @staticmethod
    def best(scores: tuple["Outcome", ...]) -> int:
        baseline = scores[0]
        safe = [i for i, row in enumerate(scores) if row.preserves(baseline)]
        return max(safe, key=lambda i: scores[i].utility)


@dataclass(frozen=True)
class FluencyPolicy:
    relevance: float = 0.4
    fluency: float = 0.2
    meaning: float = 0.6
    compliance: float = 0.4
    repetition: float = 0.2

    def __post_init__(self) -> None:
        if any(
            type(w) not in (int, float) or not 0 <= w <= 1
            for w in astuple(self)
        ):
            raise ValueError("Prediction weights must be in the range 0 to 1")

    def calibrate(self, prior: Tensor, estimates: Tensor) -> Tensor:
        return torch.lerp(prior, estimates, prior.new_tensor(astuple(self)))

    def best(
        self, raw: tuple[Outcome, ...], scores: tuple[Outcome, ...]
    ) -> int:
        baseline = scores[0]
        safe = [
            i
            for i, (prompt, row) in enumerate(zip(raw, scores, strict=True))
            if prompt.preserves(raw[0])
            and row.preserves(baseline)
            and row.relevance >= baseline.relevance - 0.10
            and row.fluency >= baseline.fluency - 0.025
            and row.repetition <= baseline.repetition + 0.10
        ]
        return max(safe, key=lambda i: scores[i].quality)


@dataclass(frozen=True)
class Choice:
    option: Option
    estimates: tuple[Outcome, ...]


@dataclass(frozen=True)
class PromptTrial:
    question: str
    features: tuple[float, ...]
    outcomes: tuple[Outcome, ...]


@dataclass(frozen=True)
class PromptStudy:
    options: tuple[Option, ...]
    trials: tuple[PromptTrial, ...]

    def __post_init__(self) -> None:
        if (
            len(set(self.options)) != len(self.options)
            or len({o.layer for o in self.options}) < 2
            or len({o.strength for o in self.options}) < 2
            or any(
                o.method != "stream" or o.final != 1.0 for o in self.options
            )
            or len(self.trials) < 28
            or len({r.question for r in self.trials}) != len(self.trials)
            or any(
                not re.fullmatch("[0-9a-f]{64}", r.question)
                or len(r.outcomes) != len(self.options)
                or not r.features
                or len(r.features) != len(self.trials[0].features)
                or not all(isfinite(x) for x in r.features)
                or not any(r.features)
                for r in self.trials
            )
        ):
            raise ValueError(
                "Expected matched steering trials for distinct questions"
            )

    def fit(self, device: torch.device) -> "JointPolicy":
        x = torch.tensor(
            [r.features for r in self.trials],
            dtype=torch.float32,
            device=device,
        )
        y = torch.tensor(
            [[astuple(o) for o in r.outcomes] for r in self.trials],
            dtype=torch.float32,
            device=device,
        )
        center = x.mean(0)
        base = y.mean(0)
        features = normalize(x - center, dim=1)
        gram = features @ features.T
        gram.diagonal().add_(0.6)
        weights = torch.linalg.solve(gram, (y - base).flatten(1))
        return JointPolicy(self.options, center, base, features.T @ weights)


@dataclass(frozen=True)
class JointPolicy:
    options: tuple[Option, ...]
    center: Tensor
    base: Tensor
    weights: Tensor

    def choose(
        self, queries: Tensor, *, fluency: FluencyPolicy | None = None
    ) -> list[Choice]:
        if (
            queries.ndim != 2
            or queries.size(1) != len(self.center)
            or not torch.isfinite(queries).all()
            or not queries.any(dim=1).all()
        ):
            raise ValueError(
                "Expected a finite question embedding for each prompt"
            )
        features = normalize(queries.float() - self.center, dim=1)
        estimates = self.base + (features @ self.weights).view(
            len(queries), *self.base.shape
        )
        estimates = estimates.clamp(-1, 1)
        estimates[:, :, [0, 1, 3, 4]] = estimates[
            :, :, [0, 1, 3, 4]
        ].clamp_min(0)
        decisions: list[Choice] = []
        if fluency is not None:
            calibrated = fluency.calibrate(self.base, estimates)
            for prompt, pooled in zip(
                estimates.tolist(), calibrated.tolist(), strict=True
            ):
                raw = tuple(Outcome(*v) for v in prompt)
                scores = tuple(Outcome(*v) for v in pooled)
                decisions.append(
                    Choice(self.options[fluency.best(raw, scores)], scores)
                )
            return decisions
        for row in estimates.tolist():
            scores = tuple(Outcome(*v) for v in row)
            decisions.append(
                Choice(self.options[Outcome.best(scores)], scores)
            )
        return decisions
