from dataclasses import dataclass
from math import sqrt
from typing import ClassVar

import torch
from torch import Tensor

from steering.branches import ComparisonSet
from steering.policy import Policy


@dataclass(frozen=True)
class Forecast:
    effects: Tensor
    error: Tensor
    supported: Tensor
    tolerance: ClassVar[float] = 0.03

    def choose(self) -> Tensor:
        gain, meaning, repeat = self.effects.unbind(-1)
        safe = (
            (meaning >= -self.tolerance)
            & (repeat <= self.tolerance)
            & self.supported
        )
        advantage = (gain - self.error).masked_fill(~safe, -torch.inf)
        best, index = advantage.max(1)
        return torch.where(
            best > self.tolerance, index.float() + 0.5, torch.ones_like(best)
        )

    def reasons(self) -> list[tuple[str, str]]:
        gain, meaning, repeat = self.effects.unbind(-1)
        selected = self.choose()[:, None] == gain.new_tensor([0.5, 1.5])
        masks = torch.stack(
            (
                ~self.supported.expand_as(gain),
                meaning < -self.tolerance,
                repeat > self.tolerance,
                gain <= self.tolerance,
                gain - self.error <= self.tolerance,
                selected,
                torch.ones_like(selected),
            ),
            dim=-1,
        )
        reasons = (
            "outside_support",
            "meaning",
            "repetition",
            "small_gain",
            "uncertain",
            "selected",
            "lower_gain",
        )
        return [
            (reasons[left], reasons[right])
            for left, right in masks.int().argmax(-1).tolist()
        ]


@dataclass(frozen=True)
class EffectModel:
    center: Tensor
    scale: Tensor
    weights: Tensor
    error: Tensor
    fields: ClassVar[tuple[str, ...]] = ("center", "scale", "weights", "error")
    minimum_questions: ClassVar[int] = 28

    def __post_init__(self) -> None:
        legacy = self.error.shape == (2,)
        if (
            self.center.shape != (5,)
            or self.scale.shape != (5,)
            or self.weights.shape != (6, 6)
            or not legacy
            and (
                self.error.ndim != 3
                or self.error.shape[1:] != (6, 2)
                or len(self.error) < self.minimum_questions
            )
            or self.scale.min() <= 0
            or legacy
            and self.error.min() < 0
            or not all(
                torch.isfinite(x).all()
                for x in (self.center, self.scale, self.weights, self.error)
            )
        ):
            raise ValueError("Invalid effect parameters")

    @staticmethod
    def design(z: Tensor) -> Tensor:
        return torch.cat((z, torch.ones_like(z[:, :1])), 1)

    @classmethod
    def jackknife(
        cls,
        x: Tensor,
        gains: Tensor,
        groups: Tensor,
        center: Tensor,
        scale: Tensor,
    ) -> Tensor:
        identifiers: list[int] = sorted(set(groups.tolist()))
        if len(identifiers) < cls.minimum_questions:
            raise ValueError("Expected at least 28 independent questions")
        estimates = []
        for question in identifiers:
            keep = groups != question
            subset = x[keep]
            location = subset.mean(0)
            spread = subset.std(0).clamp_min(1e-4)
            design = cls.design((subset - location) / spread)
            estimate = Policy._regress(design, gains[keep])
            slope = estimate[:-1] / spread[:, None]
            intercept = estimate[-1] + (center - location) @ slope
            estimates.append(
                torch.cat((slope * scale[:, None], intercept[None]))
            )
        fits = torch.stack(estimates)
        return (fits - fits.mean(0)) * sqrt((len(fits) - 1) / len(fits))

    @classmethod
    def fit(cls, samples: ComparisonSet) -> "EffectModel":
        x, y = samples.states.float(), samples.effects.float()
        if (
            x.ndim != 2
            or len(x) < cls.minimum_questions
            or x.size(1) != 5
            or y.shape != (len(x), 2, 3)
            or not torch.isfinite(x).all()
            or not torch.isfinite(y).all()
        ):
            raise ValueError(
                "Expected at least 28 complete matched observations"
            )
        center = x.mean(0)
        scale = x.std(0).clamp_min(1e-4)
        design = cls.design((x - center) / scale)
        weights = Policy._regress(design, y.flatten(1))
        error = cls.jackknife(x, y[:, :, 0], samples.groups, center, scale)
        return cls(center, scale, weights, error)

    def predict(self, states: Tensor) -> Forecast:
        z = (states.float() - self.center) / self.scale
        design = self.design(z)
        effects = (design @ self.weights).reshape(-1, 2, 3)
        penalty = self.error
        if self.error.ndim == 3:
            penalty = 1.65 * (design @ self.error).norm(dim=0)
        return Forecast(effects, penalty, z.abs().amax(1, keepdim=True) <= 3)

    def multipliers(self, states: Tensor) -> Tensor:
        return self.predict(states).choose()

    def export(self) -> dict[str, object]:
        return {
            "center": self.center.tolist(),
            "scale": self.scale.tolist(),
            "weights": self.weights.tolist(),
            "error": self.error.tolist(),
        }

    @classmethod
    def read(
        cls, values: dict[str, object], device: torch.device
    ) -> "EffectModel":
        if set(values) != set(cls.fields):
            raise ValueError("Missing or unexpected parameters")
        return cls(
            *(
                torch.tensor(values[k], dtype=torch.float32, device=device)
                for k in cls.fields
            )
        )


@dataclass(frozen=True)
class Feedback:
    model: EffectModel
    steps: ClassVar[tuple[int, ...]] = (16, 64, 128)
    duration: ClassVar[int] = 8

    def observe(self, step: int) -> bool:
        return (
            step == 0
            or step in self.steps
            or step - self.duration in self.steps
        )

    def choose(self, step: int, features: Tensor) -> Tensor:
        if step in self.steps:
            return self.model.multipliers(features)
        return torch.ones_like(features[:, 0])
