from collections import defaultdict
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from random import Random

import torch
from torch import Tensor, nn

from steering.decoder import Decoder, Runtime, Tokens
from steering.moments import Profiles


@dataclass(frozen=True)
class Channel:
    layer: int
    index: int
    score: float


@dataclass(frozen=True)
class Atlas:
    channels: dict[str, tuple[Channel, ...]]

    @classmethod
    def rank(cls, profiles: Profiles, count: int) -> "Atlas":
        rates = profiles.rates.float()
        if len(profiles.codes) < 2 or not 1 <= count <= rates.size(
            1
        ) * rates.size(2):
            raise ValueError("Invalid language or neuron count")
        values, owners = rates.topk(2, dim=0)
        sizes = rates.new_tensor(profiles.counts)[owners]
        variance = (values * (1 - values) / sizes).sum(0)
        gap = values[0] - values[1]
        contrast = gap - 2 * variance.sqrt()
        result = {}
        for i, code in enumerate(profiles.codes):
            scores = contrast.masked_fill(owners[0] != i, -torch.inf)
            best, ids = scores.flatten().topk(count)
            if best[-1] <= 0:
                raise ValueError("Insufficient language selective neurons")
            result[code] = tuple(
                Channel(j // rates.size(-1), j % rates.size(-1), score)
                for j, score in zip(ids.tolist(), best.tolist(), strict=True)
            )
        return cls(result)

    def controls(
        self, code: str, width: int, seed: int = 79
    ) -> tuple[Channel, ...]:
        rng = Random(seed)
        selected = self.channels[code]
        forbidden: dict[int, set[int]] = defaultdict(set)
        for channel in selected:
            forbidden[channel.layer].add(channel.index)
        controls: list[Channel] = []
        for layer, indices in forbidden.items():
            eligible = [j for j in range(width) if j not in indices]
            controls.extend(
                Channel(layer, j, 0.0)
                for j in rng.sample(eligible, len(indices))
            )
        return tuple(controls)

    @contextmanager
    def ablate(
        self,
        decoder: Decoder,
        code: str,
        *,
        controls: tuple[Channel, ...] | None = None,
    ) -> Iterator[None]:
        by_layer: dict[int, list[int]] = defaultdict(list)
        for channel in self.channels[code] if controls is None else controls:
            by_layer[channel.layer].append(channel.index)
        with ExitStack() as stack:
            for layer, indices in by_layer.items():

                def suppress(
                    module: nn.Module,
                    inputs: tuple[Tensor, ...],
                    output: Tensor,
                    ids: list[int] = indices,
                ) -> Tensor:
                    modified = output.clone()
                    modified[..., ids] = 0
                    return modified

                gate = decoder.layer(layer).block.get_submodule("mlp.act_fn")
                stack.enter_context(gate.register_forward_hook(suppress))
            yield

    @staticmethod
    @torch.inference_mode()
    def surprisal(runtime: Runtime, texts: list[str]) -> Tensor:
        tokens = runtime.encode(texts, False)
        if (tokens.mask.sum(1) < 2).any():
            raise ValueError("Missing context for a token prediction")
        logits = runtime.decoder.logits(
            Tokens(tokens.ids[:, :-1], tokens.mask[:, :-1])
        )
        return -logits.log_softmax(1).gather(1, tokens.ids[:, -1:]).flatten()
