from collections.abc import Iterator
from contextlib import contextmanager
from copy import copy
from dataclasses import dataclass
from typing import ClassVar

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class CycleWatch:
    initial: Tensor
    enabled: Tensor
    recent: Tensor
    window: ClassVar[int] = 32

    @classmethod
    def start(cls, risk: Tensor) -> "CycleWatch":
        if risk.ndim != 1 or not risk.numel() or not ((risk >= 0) & (risk <= 1)).all():
            raise ValueError(
                "Expected finite repetition estimates between zero and one"
            )
        initial = risk.ge(0.5)
        return cls(initial, initial.clone(), torch.zeros_like(risk, dtype=torch.long))

    def reset(self) -> None:
        self.enabled.copy_(self.initial)
        self.recent.zero_()

    def observe(self, matches: list[Tensor]) -> None:
        lag = matches[-1]
        self.recent.add_(lag.gt(0))
        if len(matches) > self.window:
            self.recent.sub_(matches[-self.window - 1].gt(0).long())
        short = lag.gt(0) & lag.le(4)
        self.enabled.logical_or_(short | self.recent.ge(8))

    def fork(self, rows: Tensor) -> "CycleWatch":
        return CycleWatch(self.initial[rows], self.enabled[rows], self.recent[rows])


class Recurrence:
    def __init__(
        self,
        batch: int,
        device: torch.device,
        stops: set[int],
        span: int = 12,
        horizon: int = 128,
        early: bool = False,
    ) -> None:
        if min(batch, span, horizon) < 1 or early and (span < 12 or horizon < 4):
            raise ValueError("Invalid recurrence window")
        self.early = early
        if early:
            periods = torch.arange(1, 5, device=device)
            lengths = torch.maximum(6 - periods, 2 * periods)
            self.ignore = torch.arange(7, -1, -1, device=device) >= lengths[:, None]
        self.span = span
        self.horizon = horizon
        self.tokens = torch.empty(
            (batch, span + horizon), dtype=torch.long, device=device
        )
        self.stops = torch.tensor(sorted(stops), dtype=torch.long, device=device)
        self.watch: CycleWatch | None = None
        self.reset()

    def monitor(self, risk: Tensor) -> None:
        if (
            self.step
            or not self.early
            or risk.shape != self.active.shape
            or risk.device != self.active.device
        ):
            raise ValueError(
                "Supply one repetition estimate per response before decoding"
            )
        self.watch = CycleWatch.start(risk)

    def reset(self) -> None:
        if self.watch is not None:
            self.watch.reset()
        self.tokens.fill_(-1)
        self.active = torch.ones(
            len(self.tokens), dtype=torch.bool, device=self.tokens.device
        )
        self.lag = torch.zeros_like(self.active, dtype=torch.long)
        self.last = torch.zeros_like(self.lag)
        self.matches: list[Tensor] = []
        self.step = 0

    def observe(self, ids: Tensor) -> Tensor:
        if ids.shape != self.active.shape or ids.dtype != torch.long:
            raise ValueError("Expected one generated token per row")
        self.step += 1
        self.active = self.active & ~ids[:, None].eq(self.stops).any(1)
        self.tokens = self.tokens.roll(-1, 1)
        self.tokens[:, -1] = ids
        if self.step > self.span:
            windows = self.tokens.unfold(1, self.span, 1)
            matches = windows[:, :-1].eq(windows[:, -1:]).all(2)
            lag = matches.flip(1).int().argmax(1) + 1
            self.lag = torch.where(self.active & matches.any(1), lag, 0)
        if self.early and self.step >= 6:
            groups = self.tokens[:, -12:].unfold(1, 8, 1)
            prior = groups[:, :-1].flip(1)
            cycle = ((prior.eq(groups[:, -1:]) & prior.ge(0)) | self.ignore).all(2)
            shortest = cycle.int().argmax(1) + 1
            fallback = self.lag if self.step > self.span else torch.zeros_like(self.lag)
            self.lag = torch.where(self.active & cycle.any(1), shortest, fallback)
        if self.step > self.span or self.early:
            self.last = torch.where(self.lag > 0, self.step, self.last)
        self.matches.append(self.lag)
        if self.watch is not None:
            self.watch.observe(self.matches)
        return self.lag

    def fork(self, rows: Tensor) -> "Recurrence":
        if rows.ndim != 1 or rows.dtype != torch.long or not rows.numel():
            raise ValueError("Expected a nonempty selection of response indices")
        branch = copy(self)
        if self.watch is not None:
            branch.watch = self.watch.fork(rows)
        branch.tokens = self.tokens.index_select(0, rows)
        branch.active = self.active.index_select(0, rows)
        branch.lag = self.lag.index_select(0, rows)
        branch.last = self.last.index_select(0, rows)
        branch.matches = []
        if self.matches:
            recent = torch.stack(self.matches).index_select(1, rows)
            branch.matches = list(recent.unbind())
        return branch

    def events(self) -> list[list[int]]:
        if not self.matches:
            return [[] for _ in range(len(self.tokens))]
        return [
            [i for i, lag in enumerate(row, 1) if lag]
            for row in torch.stack(self.matches, 1).tolist()
        ]

    @contextmanager
    def track(self, embedding: nn.Module, *, resume: bool = False) -> Iterator[None]:
        if not resume:
            self.reset()
        prefill = not resume

        def record(module: nn.Module, inputs: tuple[Tensor, ...]) -> None:
            nonlocal prefill
            ids = inputs[0]
            if ids.ndim != 2 or len(ids) != len(self.tokens):
                raise ValueError("Unexpected generation batch")
            if prefill:
                prefill = False
                return
            if ids.size(1) != 1:
                raise ValueError("Expected one cached decoding step")
            self.observe(ids[:, 0])

        with embedding.register_forward_pre_hook(record):
            yield
