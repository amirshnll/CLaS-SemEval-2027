from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn.functional import normalize

from steering.competition import Model
from steering.decoder import Decoder
from steering.moments import Profiles


@dataclass(frozen=True)
class DiffMean:
    layer: int
    strength: float

    @classmethod
    def for_model(cls, model: Model) -> "DiffMean":
        if model == Model.LLAMA:
            return cls(20, 5.0)
        if model == Model.AYA:
            return cls(4, 10.0)
        if model == Model.SMOKE:
            return cls(4, 1.0)
        raise ValueError("No reference settings for this model")

    @contextmanager
    def apply(
        self, block: nn.Module, source: Tensor, target: Tensor
    ) -> Iterator[None]:
        direction = normalize(target - source, dim=0) * self.strength

        def add(
            module: nn.Module, inputs: tuple[Tensor, ...], output: Tensor
        ) -> Tensor:
            return output + direction.to(output.dtype)

        with block.register_forward_hook(add):
            yield

    @contextmanager
    def intervene(
        self, decoder: Decoder, profiles: Profiles, source: str, target: str
    ) -> Iterator[None]:
        block = decoder.layer(self.layer).block
        values = profiles.residual[:, self.layer]
        with self.apply(
            block,
            values[profiles.index(source)],
            values[profiles.index(target)],
        ):
            yield


@dataclass(frozen=True)
class Lape:
    masks: Tensor

    @staticmethod
    def select(rates: Tensor, fraction: float = 0.05) -> Tensor:
        if (
            rates.ndim != 3
            or not rates.numel()
            or rates.size(0) < 2
            or not 0 < fraction <= 1
            or not torch.isfinite(rates).all()
            or rates.min() < 0
            or rates.max() > 1
        ):
            raise ValueError(
                "Expected activation probabilities for multiple languages"
            )
        scores = rates.float()
        cutoff = (
            scores.flatten()
            .kthvalue(max(1, round(scores.numel() * 0.95)))
            .values
        )
        active = scores > cutoff
        p = scores / scores.sum(0, keepdim=True).clamp_min(1e-12)
        entropy = -(p * p.clamp_min(1e-12).log()).sum(0)
        entropy.masked_fill_(~active.any(0), torch.inf)
        count = max(1, round(entropy.numel() * fraction))
        selected = entropy.flatten().topk(count, largest=False).indices
        keep = torch.zeros_like(entropy, dtype=torch.bool)
        keep.view(-1)[selected] = True
        return active & keep.unsqueeze(0)

    @staticmethod
    @contextmanager
    def gate(
        module: nn.Module, source: Tensor, boost: Tensor
    ) -> Iterator[None]:
        def replace(
            layer: nn.Module, inputs: tuple[Tensor, ...], output: Tensor
        ) -> Tensor:
            return output.masked_fill(source, 0) + boost.to(output.dtype)

        with module.register_forward_hook(replace):
            yield

    @contextmanager
    def intervene(
        self, decoder: Decoder, profiles: Profiles, source: str, target: str
    ) -> Iterator[None]:
        s, t = profiles.index(source), profiles.index(target)
        if (
            self.masks.shape != profiles.gates.shape
            or self.masks.size(1) != decoder.depth
        ):
            raise ValueError("Neuron masks do not match model dimensions")
        activation = profiles.gates[t] * self.masks[t]
        with ExitStack() as stack:
            for index in range(decoder.depth):
                module = decoder.layer(index).block.get_submodule("mlp.act_fn")
                stack.enter_context(
                    self.gate(module, self.masks[s, index], activation[index])
                )
            yield
