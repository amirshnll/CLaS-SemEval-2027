from dataclasses import dataclass
from enum import IntEnum
from typing import cast

import torch
from torch import Tensor


class Action(IntEnum):
    NONE = 0
    DIFFMEAN = 1
    LAPE = 2
    HEAD = 3
    LISECO = 4


@dataclass(frozen=True)
class LanguageProbe:
    normal: Tensor
    bias: float

    @classmethod
    def fit(cls, source: Tensor, target: Tensor) -> "LanguageProbe":
        left, right = source.float().mean(0), target.float().mean(0)
        difference = right - left
        weight = 2 * difference / difference.square().sum().clamp_min(1e-8)
        return cls(weight, -float(weight @ ((left + right) / 2)))

    def margin(self, states: Tensor) -> Tensor:
        return states.float() @ self.normal + self.bias


@dataclass(frozen=True)
class Alternatives:
    vectors: Tensor
    probe: LanguageProbe
    limit: float

    def updates(self, states: Tensor) -> Tensor:
        normal = self.probe.normal
        length = normal.norm().clamp_min(1e-8)
        gap = (1 - self.probe.margin(states)) / length
        correction = gap.clamp(0, self.limit).unsqueeze(-1) * (normal / length)
        fixed = self.vectors.expand(len(states), -1, -1)
        return torch.cat(
            (
                torch.zeros_like(fixed[:, :1]),
                fixed[:, 1:],
                correction[:, None],
            ),
            1,
        )


@dataclass(frozen=True)
class Policy:
    center: Tensor
    scale: Tensor
    drift: Tensor
    gain: Tensor

    @staticmethod
    def _regress(inputs: Tensor, targets: Tensor) -> Tensor:
        penalty = torch.eye(inputs.size(1), device=inputs.device)
        penalty[-1, -1] = 0
        return cast(
            Tensor,
            torch.linalg.solve(
                inputs.T @ inputs + penalty, inputs.T @ targets
            ),
        )

    @staticmethod
    def _features(z: Tensor, risk: Tensor) -> Tensor:
        return torch.cat(
            (
                z,
                z * risk[:, None],
                risk[:, None],
                torch.ones_like(risk[:, None]),
            ),
            1,
        )

    @classmethod
    def fit(cls, states: Tensor, drift: Tensor, gains: Tensor) -> "Policy":
        if (
            states.ndim != 2
            or len(states) < 2
            or gains.shape != (len(states), len(Action))
            or drift.shape != (len(states),)
        ):
            raise ValueError("Invalid calibration rows")
        center = states.mean(0)
        scale = states.std(0).clamp_min(1e-4)
        z = (states - center) / scale
        design = torch.cat((z, torch.ones_like(z[:, :1])), 1)
        weights = cls._regress(design, drift.float())
        risk = (design @ weights).clamp(0, 1)
        gain = cls._regress(cls._features(z, risk), gains - gains[:, :1])
        return cls(center, scale, weights, gain)

    def risk(self, states: Tensor) -> Tensor:
        z = (states - self.center) / self.scale
        return (z @ self.drift[:-1] + self.drift[-1]).clamp(0, 1)

    def choose(self, states: Tensor) -> Tensor:
        z = (states - self.center) / self.scale
        return (self._features(z, self.risk(states)) @ self.gain).argmax(-1)
