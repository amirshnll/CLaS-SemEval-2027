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
    context: float = 0.0
    lead: Tensor | None = None

    @contextmanager
    def apply(
        self, block: nn.Module, tokens: Tokens | None = None
    ) -> Iterator[None]:
        if self.context or self.lead is not None:
            if tokens is None:
                raise ValueError("Missing question tokens")
            with PulseBatch.expand(tokens, [self]).apply(block):
                yield
            return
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
class PulseBatch:
    tokens: Tokens
    vectors: Tensor
    steps: Tensor
    context: Tensor | None
    duration: int
    lead: Tensor | None = None

    @classmethod
    def expand(cls, tokens: Tokens, choices: Sequence[Prefix]) -> "PulseBatch":
        copies = len(choices)
        content = tokens.content
        batch = Tokens(
            tokens.ids.repeat_interleave(copies, 0),
            tokens.mask.repeat_interleave(copies, 0),
            content.repeat_interleave(copies, 0)
            if content is not None
            else None,
        )
        return cls.paired(batch, list(choices) * len(tokens.ids))

    @classmethod
    def paired(cls, tokens: Tokens, choices: Sequence[Prefix]) -> "PulseBatch":
        if (
            len(choices) != len(tokens.ids)
            or len({c.layer for c in choices}) != 1
        ):
            raise ValueError("Provide one prefix per prompt at one layer")
        vectors = torch.stack([c.vector for c in choices])
        steps = torch.tensor([c.steps for c in choices], device=vectors.device)
        scales = None
        if any(c.context for c in choices):
            if tokens.content is None or not tokens.content.any(1).all():
                raise ValueError("Missing question token mask")
            scales = vectors.new_tensor([c.context for c in choices])
        lead = None
        width = max(
            (len(c.lead) for c in choices if c.lead is not None), default=0
        )
        if width:
            tail = width + 1
            if (
                tokens.content is None
                or tokens.ids.size(1) <= width
                or tokens.content[:, -tail:].any()
                or not tokens.mask[:, -tail:].all()
            ):
                raise ValueError(
                    "The transition overlaps the question or padding"
                )
            lead = vectors.new_zeros((len(choices), width, vectors.size(1)))
            for i, c in enumerate(choices):
                if c.lead is not None:
                    length = len(c.lead)
                    lead[i, -length:] = c.lead
        return cls(
            tokens, vectors, steps, scales, max(c.steps for c in choices), lead
        )

    @contextmanager
    def apply(self, block: nn.Module) -> Iterator[None]:
        position = 0

        def edit(
            module: nn.Module, inputs: tuple[Tensor, ...], output: Tensor
        ) -> Tensor:
            nonlocal position
            if position >= self.duration:
                return output
            result = output.clone()
            if position == 0 and self.lead is not None:
                start = -self.lead.size(1) - 1
                result[:, start:-1] += self.lead.to(output.dtype)
            if (
                position == 0
                and self.context is not None
                and self.tokens.content is not None
            ):
                mask = self.tokens.content[:, :-1, None]
                shift = self.context[:, None] * self.vectors
                result[:, :-1] += mask * shift[:, None].to(output.dtype)
            delta = (self.steps > position)[:, None] * self.vectors
            result[:, -1] += delta.to(output.dtype)
            position += 1
            return result

        with block.register_forward_hook(edit):
            yield


@dataclass(frozen=True)
class Search:
    decoder: Decoder
    evidence: Tensor
    steps: int = 4
    strengths: tuple[float, ...] = (0.0, 0.35, 0.55, 0.75, 1.0, 1.25, 1.5)

    @staticmethod
    def score(
        tokens: Tensor, evidence: Tensor, pad: int, costs: Tensor
    ) -> Tensor:
        live = tokens.ne(pad)
        lengths = live.sum(-1).clamp_min(1)
        repeated = torch.zeros_like(lengths)
        for width in (1, 2, 3):
            matches = (
                tokens[..., width:].eq(tokens[..., :-width])
                & live[..., width:]
            )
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
                ResidualPool.collect(self.decoder, texts, layers)
                for texts in contrasts
            )
            protection = {
                i: Protection.fit(left[i] - right[i], 4) for i in layers
            }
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
