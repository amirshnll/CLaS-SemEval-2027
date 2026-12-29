from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn.functional import cosine_similarity


@dataclass(frozen=True)
class Vocabulary:
    evidence: Tensor

    @classmethod
    def fit(
        cls, source: Tensor, target: Tensor, size: int, excluded: list[int]
    ) -> "Vocabulary":
        def counts(tokens: Tensor) -> Tensor:
            freqs = torch.bincount(tokens.flatten(), minlength=size).float()
            freqs[excluded] = 0.0
            return freqs

        left, right = counts(source), counts(target)
        mass = (left.sum() + right.sum()) / 2
        left = left * mass / left.sum().clamp_min(1)
        right = right * mass / right.sum().clamp_min(1)
        return cls((right - left) / (right + left + 1))

    def expected(self, logits: Tensor) -> Tensor:
        return logits.float().softmax(-1) @ self.evidence

    def drift(self, tokens: Tensor) -> Tensor:
        beginning, end = self.evidence[tokens].chunk(2, dim=-1)
        return (beginning.mean(-1) < -0.05) & (end.mean(-1) < -0.05)


@dataclass(frozen=True)
class Outcomes:
    vocabulary: Vocabulary
    pad: int

    def compare(
        self, tokens: Tensor, meanings: Tensor, cost: Tensor
    ) -> Tensor:
        valid = tokens.ne(self.pad)
        length = valid.sum(-1).clamp_min(1)
        language = (self.vocabulary.evidence[tokens] * valid).sum(-1) / length
        semantic = cosine_similarity(meanings, meanings[:, :1], dim=-1)
        repetitions = (
            (tokens[..., 1:] == tokens[..., :-1]) & valid[..., 1:]
        ).sum(-1) / length
        value = language + 0.4 * semantic - 0.4 * repetitions - 0.05 * cost
        value = value.masked_fill(~valid.any(-1), -2.0)
        return value - value[:, :1]
