from collections.abc import Iterator
from contextlib import contextmanager

import torch
from torch import Tensor, nn
from torch.nn.functional import normalize
from transformers.cache_utils import DynamicCache

from steering.anticipation import Preview
from steering.decoder import Decoder
from steering.lookahead import Lookahead
from steering.recurrence import Recurrence
from steering.rollout import Rollout


class Watch:
    def __init__(
        self, preview: Preview, history: Recurrence, gain: float
    ) -> None:
        if preview.cues is None or not 0 <= gain <= 10:
            raise ValueError("Expected language cues and bounded gain")
        self.preview = preview
        self.cues = preview.cues
        self.gain = gain
        self.last = torch.full_like(history.last, -8)
        self.frames: list[Tensor] = []
        self.paths: Tensor | None = None
        self.step = 0

    def foreign(self, ids: Tensor) -> Tensor:
        return self.cues.marked(self.cues.source, ids)

    @staticmethod
    def ready(h: Recurrence) -> Tensor:
        return torch.logical_and(
            h.active, (h.last == 0) | (h.step - h.last >= 8)
        )

    def issue(self, h: Recurrence, paths: Tensor) -> None:
        if (
            paths.ndim != 2
            or len(paths) != len(h.active)
            or not 6 <= paths.size(1) <= 16
        ):
            raise ValueError("Expected a complete forecast for every response")
        stops = paths[:, :, None].eq(h.stops).any(2)
        foreign = self.foreign(paths) & stops.cumsum(1).eq(0)
        start = foreign.int().argmax(1)
        offsets = torch.arange(paths.size(1), device=paths.device)
        support = (foreign & (offsets < start[:, None] + 4)).sum(1)
        scope = (start >= 1) & (start <= paths.size(1) - 4) & (support >= 2)
        eligible = (
            self.preview.established(h.tokens[:, -16:])
            & self.cues.prose(h.tokens, paths, start)
            & self.ready(h)
            & (h.step - self.last > 8)
        )
        warn = scope & eligible
        self.step = h.step
        self.paths = paths
        self.last.masked_fill_(warn, h.step)
        lead = torch.where(warn, start + 1, 0).float()
        zero = torch.zeros_like(lead)
        self.frames.append(
            torch.stack([torch.full_like(lead, h.step), lead, zero, zero], 1)
        )

    def confirm(self, h: Recurrence, scores: Tensor) -> Tensor:
        elapsed = h.step - self.step
        if self.paths is None or not 1 <= elapsed <= self.paths.size(1) - 4:
            return torch.zeros_like(self.last, dtype=torch.float32)
        frame = self.frames[-1]
        matches = h.tokens[:, -elapsed:].eq(self.paths[:, :elapsed]).all(1)
        due = (frame[:, 1] == elapsed + 1) & matches & self.ready(h)
        risk = self.preview.risk(h.tokens, scores)
        confirmed = self.preview.alert(risk, due) & self.foreign(
            scores.argmax(1)
        )
        gain = self.gain * risk * confirmed
        frame[:, 2].copy_(torch.where(due, risk, frame[:, 2]))
        frame[:, 3].copy_(torch.where(due, gain, frame[:, 3]))
        return gain

    def readings(self) -> list[list[dict[str, float]]]:
        if not self.frames:
            return [[] for _ in range(len(self.last))]
        return [
            [
                {
                    "step": int(step),
                    "lead": int(lead),
                    "risk": risk,
                    "gain": gain,
                }
                for step, lead, risk, gain in row
                if lead
            ]
            for row in torch.stack(self.frames, 1).tolist()
        ]


class Horizon:
    def __init__(
        self,
        preview: Preview,
        gain: float,
        branch: Rollout,
        mask: Tensor,
        width: int,
    ) -> None:
        if type(width) is not int or not 6 <= width <= 16:
            raise ValueError("Expected 6 to 16 tokens for a sustained switch")
        self.preview = preview
        self.gain = gain
        self.branch = branch
        self.mask = mask
        self.width = width
        self.watch: Watch | None = None

    def layer(self, decoder: Decoder) -> int:
        return decoder.depth - 1

    @contextmanager
    def observe(
        self, decoder: Decoder, history: Recurrence, axis: Tensor
    ) -> Iterator[None]:
        block = decoder.layer(self.layer(decoder)).block
        watch = Watch(self.preview, history, self.gain)
        self.watch = watch
        direction = normalize(axis.float(), dim=0)

        def edit(
            module: nn.Module,
            inputs: tuple[Tensor, ...],
            kwargs: dict[str, object],
            output: Tensor,
        ) -> Tensor:
            step = history.step
            if step < 8:
                return output
            cache = kwargs.get("past_key_values")
            if not isinstance(cache, DynamicCache) or output.shape != (
                len(history.active),
                1,
                len(axis),
            ):
                raise ValueError("Expected a single cached Llama step")
            scores = Lookahead.project(decoder, output[:, 0])
            gain = watch.confirm(history, scores)
            adjusted = output
            if self.gain:
                change = gain[:, None] * direction
                adjusted = output + change[:, None].to(output.dtype)
            if (step - 8) % (self.width - 4) == 0:
                mask = torch.cat(
                    (self.mask, self.mask.new_ones((len(output), step))), 1
                )
                if self.gain:
                    scores = Lookahead.project(decoder, adjusted[:, 0])
                paths = self.branch.extend(
                    scores.argmax(1), cache, mask, self.width
                )
                watch.issue(history, paths)
            return adjusted

        with block.register_forward_hook(edit, with_kwargs=True):
            yield

    def readings(self) -> list[list[dict[str, float]]]:
        return self.watch.readings() if self.watch is not None else []
