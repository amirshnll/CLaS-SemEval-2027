from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from statistics import fmean

import torch
from torch import Tensor

from steering.paired import Estimate
from steering.prefix import Prefix
from steering.ranking import Setting


@dataclass(frozen=True)
class Stability:
    rates: list[float]
    worst_gain: float
    spread: float
    change: Estimate

    @staticmethod
    def infer(prefix: Prefix, direction: Tensor, count: int) -> Setting:
        ratio = float(
            (prefix.vector @ direction)
            / direction.square().sum().clamp_min(1e-10)
        )
        if not torch.allclose(
            prefix.vector, ratio * direction, atol=1e-4, rtol=1e-3
        ):
            raise ValueError(
                "The reference direction does not reproduce this prefix"
            )
        return Setting(
            prefix.layer, count, ratio, prefix.steps, prefix.context
        )

    @staticmethod
    def windows(size: int, offsets: Sequence[int]) -> list[int]:
        ordered = sorted(offsets)
        if (
            size < 1
            or len(ordered) < 3
            or ordered[0] < 0
            or any(b - a < size for a, b in pairwise(ordered))
        ):
            raise ValueError("Provide at least three disjoint windows")
        return ordered

    @classmethod
    def compare(
        cls, baseline: Sequence[bool], replicates: Sequence[Sequence[bool]]
    ) -> "Stability":
        return cls.paired([baseline] * len(replicates), replicates)

    @classmethod
    def paired(
        cls,
        baselines: Sequence[Sequence[bool]],
        replicates: Sequence[Sequence[bool]],
    ) -> "Stability":
        if len(replicates) < 3:
            raise ValueError("Expected at least three replicas")
        differences = [
            [float(b) - float(a) for a, b in zip(first, second, strict=True)]
            for first, second in zip(baselines, replicates, strict=True)
        ]
        change = Estimate.cluster(differences)
        rates = [fmean(r) for r in replicates]
        return cls(
            rates,
            min(fmean(r) for r in differences),
            max(rates) - min(rates),
            change,
        )
