from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn.functional import normalize


@dataclass(frozen=True)
class LanguageSpace:
    centers: Tensor

    def direction(self, source: int, target: int) -> Tensor:
        return normalize(self.centers[target] - self.centers[source], dim=-1)

    def specific(self, target: int, count: int) -> Tensor:
        rates = self.centers.float()
        p = rates / rates.sum(0).clamp_min(1e-8)
        entropy = -torch.special.xlogy(p, p).sum(0)
        eligible = (p[target] > 1 / len(p)) & (p[target] == p.amax(0))
        indices = torch.where(eligible)[0]
        order = entropy[indices].argsort(stable=True)
        return indices[order[:count]]


@dataclass(frozen=True)
class Protection:
    basis: Tensor

    @classmethod
    def fit(cls, contrasts: Tensor, rank: int) -> "Protection":
        if rank < 0:
            raise ValueError("Negative protection rank")
        if not rank or not contrasts.numel():
            return cls(contrasts[:0])
        _, values, axes = torch.linalg.svd(
            contrasts.float(), full_matrices=False
        )
        return cls(axes[values > values[0] * 1e-5][:rank])

    def apply(self, delta: Tensor) -> Tensor:
        return delta - (delta @ self.basis.T) @ self.basis
