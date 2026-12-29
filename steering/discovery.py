from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn.functional import normalize

from steering.decoder import Decoder, Tokens
from steering.features import LanguageSpace, Protection
from steering.hooks import Edit, Layer, Patch, Recorder, Sample
from steering.outcomes import Vocabulary
from steering.policy import Alternatives, LanguageProbe


@dataclass(frozen=True)
class Components:
    neurons: Tensor
    head: Tensor

    @classmethod
    def select(
        cls, source: Sample, target: Sample, heads: int, count: int
    ) -> "Components":
        rates = LanguageSpace(
            torch.stack(
                [(s.neurons > 0).float().mean(0) for s in (source, target)]
            )
        )
        neurons = torch.cat(
            (rates.specific(1, count), rates.specific(0, count))
        )
        shift = (target.heads - source.heads).mean(0).reshape(heads, -1)
        index = shift.norm(dim=1).argmax()
        width = shift.size(1)
        head = torch.arange(width, device=index.device) + width * index
        return cls(neurons, head)

    @staticmethod
    def project(module: nn.Module, delta: Tensor, indices: Tensor) -> Tensor:
        weights = module.get_parameter("weight")
        return weights[:, indices].float() @ delta[:, indices].mean(0)


@dataclass(frozen=True)
class Evidence:
    layer: int
    residual_effect: float
    neuron_effect: float
    head_effect: float
    neurons: list[int]
    head: int

    @property
    def strength(self) -> float:
        return max(self.residual_effect, self.neuron_effect, self.head_effect)


@dataclass(frozen=True)
class DiscoveryResult:
    index: int
    alternatives: Alternatives
    protection: Protection
    evidence: list[Evidence]


@dataclass(frozen=True)
class Discovery:
    decoder: Decoder
    vocabulary: Vocabulary
    neuron_count: int = 32
    rank: int = 4
    strength: float = 1.0

    def _capture(self, layer: Layer, batch: Tokens) -> Sample:
        trace = Recorder(layer)
        with trace.record():
            self.decoder.logits(batch)
        return trace.sample

    def _effects(
        self,
        index: int,
        batch: Tokens,
        selection: Components,
        donor: Sample,
        base: float,
    ) -> Evidence:
        layer = self.decoder.layer(index)

        def score() -> float:
            return (
                float(
                    self.vocabulary.expected(self.decoder.logits(batch)).mean()
                )
                - base
            )

        with Patch(layer.neurons, selection.neurons, donor.neurons).apply():
            neurons = score()
        with Patch(layer.attention, selection.head, donor.heads).apply():
            heads = score()
        with Edit(layer.block, lambda x: donor.residual - x).apply():
            residual = score()
        return Evidence(
            index,
            residual,
            neurons,
            heads,
            selection.neurons.tolist(),
            int(selection.head[0]) // len(selection.head),
        )

    def _options(
        self, layer: Layer, selection: Components, left: Sample, right: Sample
    ) -> Alternatives:
        centers = LanguageSpace(
            torch.stack([left.residual.mean(0), right.residual.mean(0)])
        )
        direction = centers.direction(0, 1)
        neurons = selection.project(
            layer.neurons, right.neurons - left.neurons, selection.neurons
        )
        heads = selection.project(
            layer.attention, right.heads - left.heads, selection.head
        )
        axes = torch.stack(
            [torch.zeros_like(direction), direction, neurons, heads]
        )
        limit = (
            float((centers.centers[1] - centers.centers[0]).norm())
            * self.strength
        )
        return Alternatives(
            normalize(axes, dim=-1) * limit,
            LanguageProbe.fit(left.residual, right.residual),
            limit,
        )

    @torch.inference_mode()
    def find(
        self,
        source: Tokens,
        target: Tokens,
        indices: list[int],
        contrasts: tuple[Tokens, Tokens] | None = None,
    ) -> DiscoveryResult:
        n = len(source.ids)
        if n != len(target.ids) or n < 4 or not indices:
            raise ValueError(
                "Provide at least four aligned sentences and one layer"
            )
        split = n - max(1, n // 4)
        fit_left = Tokens(source.ids[:split], source.mask[:split])
        fit_right = Tokens(target.ids[:split], target.mask[:split])
        held_left = Tokens(source.ids[split:], source.mask[split:])
        held_right = Tokens(target.ids[split:], target.mask[split:])
        base = float(
            self.vocabulary.expected(self.decoder.logits(held_left)).mean()
        )
        results: list[tuple[Evidence, Alternatives]] = []
        for index in indices:
            layer = self.decoder.layer(index)
            left, right = (
                self._capture(layer, fit_left),
                self._capture(layer, fit_right),
            )
            selection = Components.select(
                left, right, layer.head_count, self.neuron_count
            )
            donor = self._capture(layer, held_right)
            evidence = self._effects(index, held_left, selection, donor, base)
            results.append(
                (evidence, self._options(layer, selection, left, right))
            )
        best, options = max(results, key=lambda entry: entry[0].strength)
        chosen = self.decoder.layer(best.layer)
        differences = options.vectors[:0]
        if contrasts is not None:
            positive, negative = contrasts
            differences = (
                self._capture(chosen, positive).residual
                - self._capture(chosen, negative).residual
            )
        protection = Protection.fit(differences, self.rank)
        return DiscoveryResult(
            best.layer, options, protection, [item for item, _ in results]
        )
