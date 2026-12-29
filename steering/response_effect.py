import re
from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
from typing import ClassVar

import torch
from torch import Tensor

from steering.impact import ImpactProbe, Intervention
from steering.ranking import Assessment


@dataclass(frozen=True)
class Observation:
    question: str
    features: tuple[float, ...]
    effects: tuple[float, ...]

    @staticmethod
    def fingerprint(question: str) -> str:
        text = " ".join(question.casefold().split())
        if not text:
            raise ValueError("Missing intervention question")
        return sha256(text.encode()).hexdigest()

    @classmethod
    def paired(
        cls,
        question: str,
        point: Intervention,
        before: Assessment,
        after: Assessment,
        relevance: int,
        fluency: int,
    ) -> "Observation":
        if (
            point.step < 1
            or point.applied
            or any(
                type(x) is not int or abs(x) > 2 for x in (relevance, fluency)
            )
        ):
            raise ValueError(
                "Expected unmodified prefix and two paired grades"
            )
        a, b = before.fidelity, after.fidelity
        harm = (
            b.empty
            or (before.hit and not after.hit)
            or (not before.hit and after.hit and b.repetition_rate > 0.5)
            or (a.repetition_rate <= 0.5 < b.repetition_rate)
            or (a.margin > 0 >= b.margin)
            or b.missing_numbers > a.missing_numbers
        )
        return cls(
            cls.fingerprint(question),
            point.features,
            (
                b.similarity - a.similarity,
                float(relevance),
                float(fluency),
                a.repetition_rate - b.repetition_rate,
                float(harm),
            ),
        )


@dataclass(frozen=True)
class Estimate:
    effects: Tensor
    supported: Tensor

    def allow(self) -> Tensor:
        meaning, relevance, fluency, reduction, risk = self.effects.unbind(1)
        return torch.logical_and(
            self.supported,
            (meaning >= 0)
            & (relevance >= 0)
            & (fluency >= 0)
            & (reduction > 0)
            & (risk <= 0.2),
        )


@dataclass(frozen=True)
class ResponseEffect:
    questions: tuple[str, ...]
    center: Tensor
    scale: Tensor
    states: Tensor
    effects: Tensor
    neighbors: ClassVar[int] = 5
    minimum: ClassVar[int] = 28

    @classmethod
    def fit(
        cls, rows: Sequence[Observation], device: torch.device | None = None
    ) -> "ResponseEffect":
        device = device or torch.device("cpu")
        questions = tuple(r.question for r in rows)
        if (
            len(rows) < cls.minimum
            or len(set(questions)) != len(rows)
            or any(not re.fullmatch("[a-f0-9]{64}", key) for key in questions)
            or any(
                len(r.features) != len(ImpactProbe.fields)
                or len(r.effects) != 5
                or not all(isfinite(x) for x in (*r.features, *r.effects))
                or any(abs(x) > 2 for x in r.effects[:3])
                or abs(r.effects[3]) > 1
                or r.effects[4] not in (0.0, 1.0)
                for r in rows
            )
        ):
            raise ValueError(
                "Expected independent finite paired interventions"
            )
        x = torch.tensor(
            [r.features for r in rows], dtype=torch.float32, device=device
        )
        y = torch.tensor(
            [r.effects for r in rows], dtype=torch.float32, device=device
        )
        center = x.mean(0)
        scale = x.std(0).clamp_min(1e-4)
        return cls(questions, center, scale, (x - center) / scale, y)

    def estimate(self, features: Tensor) -> Estimate:
        if (
            features.ndim != 2
            or features.size(1) != len(self.center)
            or not torch.isfinite(features).all()
        ):
            raise ValueError("Expected one finite feature vector per decision")
        z = (features.float() - self.center) / self.scale
        distances = (z[:, None] - self.states).square().mean(2)
        nearest = distances.argsort(dim=1, stable=True)[:, : self.neighbors]
        radius = distances.gather(1, nearest)[:, -1]
        supported = (radius <= 2.0) & (z.abs().amax(1) <= 3.0)
        return Estimate(self.effects[nearest].mean(1), supported)

    def allow(self, features: Tensor) -> Tensor:
        return self.estimate(features).allow()
