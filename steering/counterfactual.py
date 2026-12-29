from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from transformers.cache_utils import DynamicCache

from steering.decoder import Decoder
from steering.lookahead import Lookahead
from steering.recurrence import Recurrence
from steering.rollout import Rollout


@dataclass(frozen=True)
class Trajectory:
    tokens: tuple[int, ...]
    matches: int
    ended: bool

    @classmethod
    def read(
        cls, ids: list[int], lags: list[int], stops: set[int]
    ) -> "Trajectory":
        tokens = []
        matches = 0
        for token, lag in zip(ids, lags, strict=True):
            tokens.append(token)
            if token in stops:
                return cls(tuple(tokens), matches, True)
            matches += int(lag > 0)
        return cls(tuple(tokens), matches, False)


@dataclass(frozen=True)
class Forecast:
    control: Trajectory
    treatment: Trajectory

    @property
    def improves(self) -> bool:
        return (
            self.treatment.matches < self.control.matches
            and len(self.treatment.tokens) >= len(self.control.tokens)
            and (not self.treatment.ended or self.control.ended)
        )


Resume = Callable[[Decoder, Recurrence, Tensor], AbstractContextManager[None]]


class PairedRollout:
    def __init__(self, decoder: Decoder, layer: int, mask: Tensor) -> None:
        self.rollout = Rollout(decoder)
        self.shadow = Decoder(self.rollout.model, decoder.pad)
        self.layer = layer
        self.block = decoder.layer(layer).block
        self.mask = mask
        self.cache: DynamicCache | None = None

    @contextmanager
    def capture(self) -> Iterator[None]:
        def remember(
            module: nn.Module,
            args: tuple[Tensor, ...],
            kwargs: dict[str, object],
        ) -> None:
            cache = kwargs.get("past_key_values")
            if not isinstance(cache, DynamicCache):
                raise TypeError("Expected a dynamic Llama generation cache")
            self.cache = cache

        with self.block.register_forward_pre_hook(remember, with_kwargs=True):
            try:
                yield
            finally:
                self.cache = None

    def _prefix(self, rows: Tensor, length: int) -> DynamicCache:
        if self.cache is None or len(self.cache) != self.shadow.depth:
            raise ValueError("Missing live generation prefix")
        pairs = []
        for i, (key, value) in enumerate(self.cache):
            if key.size(2) != length - int(i > self.layer):
                raise ValueError("Cache and intervention positions disagree")
            pairs.append(
                (key.index_select(0, rows), value.index_select(0, rows))
            )
        return DynamicCache(ddp_cache_data=pairs)

    def _next(
        self, states: Tensor, cache: DynamicCache, mask: Tensor
    ) -> Tensor:
        positions = mask.long().sum(1, keepdim=True) - 1
        rotary = self.shadow.model.get_submodule("model.rotary_emb")
        embeddings = rotary(states, positions)
        position = positions.new_tensor([mask.size(1) - 1])
        attention = mask[:, None, None, :].bool()
        for i in range(self.layer + 1, self.shadow.depth):
            states = self.shadow.layer(i).block(
                states,
                attention_mask=attention,
                position_ids=positions,
                past_key_values=cache,
                cache_position=position,
                position_embeddings=embeddings,
            )
        return Lookahead.project(self.shadow, states[:, 0]).argmax(1)

    @torch.inference_mode()
    def predict(
        self,
        history: Recurrence,
        selected: Tensor,
        control: Tensor,
        treatment: Tensor,
        width: int,
        resume: Resume | None = None,
    ) -> list[Forecast]:
        if (
            type(width) is not int
            or not 2 <= width <= 32
            or selected.shape != history.active.shape
            or selected.dtype != torch.bool
            or not selected.any()
            or (selected & ~history.active).any()
            or control.ndim != 2
            or control.shape != treatment.shape
            or len(control) != len(selected)
            or len(self.mask) != len(selected)
        ):
            raise ValueError(
                "Expected active rows with two matching intervention states"
            )
        rows = selected.nonzero().flatten().repeat_interleave(2)
        branch = history.fork(rows)
        prompt = self.mask.index_select(0, rows)
        mask = torch.cat(
            (prompt, prompt.new_ones((len(rows), history.step))), 1
        )
        self.rollout.check_length(mask.size(1) + width - 1)
        cache = self._prefix(rows, mask.size(1))
        states = torch.stack(
            (control[selected], treatment[selected]), 1
        ).flatten(0, 1)
        first = self._next(states[:, None], cache, mask)
        embedding = self.shadow.model.get_submodule("model.embed_tokens")
        hooks = (
            resume(self.shadow, branch, rows)
            if resume is not None
            else nullcontext()
        )
        with branch.track(embedding, resume=True), hooks:
            tokens = self.rollout.extend(first, cache, mask, width)
        branch.observe(tokens[:, -1])
        lags = torch.stack(branch.matches[-width:], 1)
        stops = set(branch.stops.tolist())
        paths = [
            Trajectory.read(ids, matches, stops)
            for ids, matches in zip(
                tokens.tolist(), lags.tolist(), strict=True
            )
        ]
        return [
            Forecast(a, b)
            for a, b in zip(paths[::2], paths[1::2], strict=True)
        ]
