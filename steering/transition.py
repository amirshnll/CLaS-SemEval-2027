from contextlib import ExitStack
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from steering.decoder import Decoder, Tokens
from steering.prefix import Prefix


@dataclass(frozen=True)
class Transition:
    layer: int
    shift: Tensor

    def prefix(self, strength: float, final: float) -> Prefix:
        vector = self.shift * strength
        lead = vector[:-1].clone() if len(vector) > 1 else None
        return Prefix(self.layer, 1, vector[-1] * final, lead=lead)

    @staticmethod
    def width(batch: Tokens) -> int:
        if batch.content is None or not batch.content.any(1).all():
            raise ValueError("Missing question span")
        same = (
            batch.ids.eq(batch.ids[:1])
            & batch.mask.bool()
            & ~batch.content.bool()
        )
        count = int(same.all(0).flip(0).long().cumprod(0).sum())
        if count == 0:
            raise ValueError("No consistent suffix after the user message")
        return count

    @classmethod
    @torch.inference_mode()
    def fit(
        cls,
        decoder: Decoder,
        source: Tokens,
        target: Tokens,
        layers: list[int],
    ) -> dict[int, "Transition"]:
        width = min(cls.width(source), cls.width(target))
        if not torch.equal(
            source.ids[0, -width:], target.ids[0, -width:]
        ) or len(source.ids) != len(target.ids):
            raise ValueError("Mismatched language templates or examples")
        left, right = (
            cls.collect(decoder, b, layers, width) for b in (source, target)
        )
        return {i: cls(i, right[i] - left[i]) for i in layers}

    @staticmethod
    def collect(
        decoder: Decoder, batch: Tokens, layers: list[int], width: int
    ) -> dict[int, Tensor]:
        outputs: dict[int, Tensor] = {}
        with ExitStack() as stack:
            for index in layers:

                def capture(
                    module: nn.Module,
                    inputs: tuple[Tensor, ...],
                    output: Tensor,
                    i: int = index,
                ) -> None:
                    outputs[i] = output[:, -width:].float().mean(0)

                block = decoder.layer(index).block
                stack.enter_context(block.register_forward_hook(capture))
            decoder.logits(batch)
        return outputs
