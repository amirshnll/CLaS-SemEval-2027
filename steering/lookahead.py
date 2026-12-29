from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import partial
from typing import cast

import torch
from torch import Tensor, nn
from torch.nn.functional import normalize

from steering.anticipation import Preview
from steering.decoder import Decoder
from steering.recurrence import Recurrence


class Lookahead:
    def __init__(self, preview: Preview, gain: float) -> None:
        if not 0 <= gain <= 10:
            raise ValueError("Invalid anticipatory gain")
        self.preview = preview
        self.gain = gain
        self.samples: list[Tensor] = []
        self.batch = 0

    @staticmethod
    def project(decoder: Decoder, x: Tensor) -> Tensor:
        norm = decoder.model.get_submodule("model.norm")
        head = decoder.model.get_submodule("lm_head")
        scale = float(getattr(decoder.model, "logit_scale", 1.0))
        return cast(Tensor, head(norm(x[:, None]))[:, 0] * scale)

    def layer(self, decoder: Decoder) -> int:
        if self.preview.cues is not None and not self.preview.cues.shared:
            return decoder.depth - 1
        return max(0, decoder.depth - 2)

    @contextmanager
    def observe(
        self, decoder: Decoder, history: Recurrence, axis: Tensor
    ) -> Iterator[None]:
        layer = decoder.layer(self.layer(decoder))
        with self.attach(
            layer.block, history, axis, partial(self.project, decoder)
        ):
            yield

    @contextmanager
    def attach(
        self,
        block: nn.Module,
        history: Recurrence,
        axis: Tensor,
        project: Callable[[Tensor], Tensor],
    ) -> Iterator[None]:
        self.samples.clear()
        self.batch = len(history.active)
        direction = normalize(axis.float(), dim=0)
        last = torch.full_like(history.last, -8)

        def edit(
            module: nn.Module, inputs: tuple[Tensor, ...], output: Tensor
        ) -> Tensor:
            if history.step < 8:
                return output
            if output.shape != (self.batch, 1, len(direction)):
                raise ValueError("Expected a single cached state")
            scores = project(output[:, 0])
            risk = self.preview.risk(history.tokens, scores)
            calm = (history.last == 0) | (history.step - history.last >= 8)
            accepted = (
                self.preview.alert(risk, history.active)
                & calm
                & (history.step - last > 8)
            )
            last.masked_fill_(accepted, history.step)
            gain = self.gain * risk * accepted
            self.samples.append(torch.stack([risk, gain, accepted], 1))
            if self.gain == 0:
                return output
            change = gain[:, None] * direction
            return cast(Tensor, output + change[:, None].to(output.dtype))

        with block.register_forward_hook(edit):
            yield

    def readings(self) -> list[list[dict[str, float]]]:
        if not self.samples:
            return [[] for _ in range(self.batch)]
        return [
            [
                {"step": i, "risk": risk, "gain": gain}
                for i, (risk, gain, alert) in enumerate(row, 8)
                if alert
            ]
            for row in torch.stack(self.samples, 1).tolist()
        ]
