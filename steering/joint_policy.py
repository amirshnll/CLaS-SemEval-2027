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
            for v in (self.relevance, self.fluency, self.compliance, self.repetition)
        ):
            raise ValueError("Invalid joint outcome")

    @property
    def utility(self) -> float:
        metrics = (self.relevance, self.fluency, self.compliance)
        harmonic = 3.0 / sum(1.0 / max(v, 1e-6) for v in metrics)
        return harmonic * max(0.0, self.meaning) * (1.0 - self.repetition)

    @staticmethod
    def best(scores: tuple["Outcome", ...]) -> int:
        baseline = scores[0]
        safe = [
            i
            for i, row in enumerate(scores)
            if row.meaning >= baseline.meaning - 0.02
            and row.compliance >= baseline.compliance - 0.05
        ]
        return max(safe, key=lambda i: scores[i].utility)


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
            or any(o.method != "stream" or o.final != 1.0 for o in self.options)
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
            raise ValueError("Expected matched steering trials for distinct questions")

    def fit(self, device: torch.device) -> "JointPolicy":
        x = torch.tensor(
            [r.features for r in self.trials], dtype=torch.float32, device=device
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

    def choose(self, queries: Tensor) -> list[Choice]:
        if (
            queries.ndim != 2
            or queries.size(1) != len(self.center)
            or not torch.isfinite(queries).all()
            or not queries.any(dim=1).all()
        ):
            raise ValueError("Expected a finite question embedding for each prompt")
        features = normalize(queries.float() - self.center, dim=1)
        estimates = self.base + (features @ self.weights).view(
            len(queries), *self.base.shape
        )
        estimates = estimates.clamp(-1, 1)
        estimates[:, :, [0, 1, 3, 4]] = estimates[:, :, [0, 1, 3, 4]].clamp_min(0)
        decisions = []
        for row in estimates.tolist():
            scores = tuple(Outcome(*v) for v in row)
            decisions.append(Choice(self.options[Outcome.best(scores)], scores))
        return decisions
