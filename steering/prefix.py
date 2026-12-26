from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from steering.decoder import Decoder, Tokens
from steering.features import Protection
from steering.hooks import Edit
from steering.pooling import ResidualPool


@dataclass(frozen=True)
class Prefix:
    layer: int
    steps: int
    vector: Tensor

    @contextmanager
    def apply(self, block: nn.Module) -> Iterator[None]:
        remaining = self.steps

        def pulse(states: Tensor) -> Tensor:
            nonlocal remaining
            if remaining <= 0:
                return torch.zeros_like(states)
            remaining -= 1
            return self.vector.expand_as(states)

        with Edit(block, pulse).apply():
            yield


@dataclass(frozen=True)
class Search:
    decoder: Decoder
    evidence: Tensor
    steps: int = 4
    strengths: tuple[float, ...] = (0.0, 0.35, 0.55, 0.75, 1.0, 1.25, 1.5)

    @staticmethod
    def score(tokens: Tensor, evidence: Tensor, pad: int, costs: Tensor) -> Tensor:
        live = tokens.ne(pad)
        lengths = live.sum(-1).clamp_min(1)
        repeated = torch.zeros_like(lengths)
        for width in (1, 2, 3):
            matches = tokens[..., width:].eq(tokens[..., :-width]) & live[..., width:]
            repeated = torch.maximum(repeated, matches.sum(-1))
        language = (evidence[tokens] * live).sum(-1) / lengths
        score = language - 1.1 * repeated / lengths - 0.04 * costs
        score.masked_fill_(lengths < 2, -3.0)
        return (score - score[:, :1]).mean(0)

    def select(
        self,
        layers: list[int],
        raw: tuple[Tokens, Tokens],
        prompts: Sequence[Tokens],
        contrasts: tuple[Tokens, Tokens] | None,
    ) -> tuple[Prefix | None, dict[int, list[float]]]:
        source, target = (
            ResidualPool.collect(self.decoder, texts, layers) for texts in raw
        )
        protection: dict[int, Protection] = {}
        if contrasts is not None:
            left, right = (
                ResidualPool.collect(self.decoder, texts, layers) for texts in contrasts
            )
            protection = {i: Protection.fit(left[i] - right[i], 4) for i in layers}
        scores: dict[int, list[float]] = {}
        best: Prefix | None = None
        highest = 0.0
        for index in layers:
            delta = (target[index] - source[index]).mean(0)
            if index in protection:
                delta = protection[index].apply(delta)
            candidate, values = self.evaluate(index, delta, prompts)
            scores[index] = values.tolist()
            gain = max(scores[index])
            if gain > highest:
                best = candidate
                highest = gain
        return best, scores

    def evaluate(
        self, layer: int, delta: Tensor, batches: Sequence[Tokens]
    ) -> tuple[Prefix, Tensor]:
        scales = delta.new_tensor(self.strengths)
        shifts = scales[:, None] * delta
        scores = torch.zeros_like(scales)
        count = 0
        for batch in batches:
            size = len(batch.ids)
            scores += self._batch_scores(layer, shifts, scales, batch) * size
            count += size
        if not count:
            raise ValueError("No calibration questions")
        scores /= count
        best = int(scores.argmax())
        return Prefix(layer, self.steps, shifts[best].clone()), scores

    def _batch_scores(
        self, layer: int, shifts: Tensor, scales: Tensor, batch: Tokens
    ) -> Tensor:
        copies = len(scales)
        branches = Tokens(
            batch.ids.repeat_interleave(copies, 0),
            batch.mask.repeat_interleave(copies, 0),
        )
        prefix = Prefix(layer, self.steps, shifts.repeat(len(batch.ids), 1))
        with prefix.apply(self.decoder.layer(layer).block):
            generated = self.decoder.generate(branches, self.steps + 6)
        ids = generated.view(len(batch.ids), copies, -1)
        return self.score(ids, self.evidence, self.decoder.pad, scales)
