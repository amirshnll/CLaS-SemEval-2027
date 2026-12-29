from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import ClassVar

import torch
from torch import Tensor, nn
from torch.nn.functional import normalize

from steering.impact import ImpactProbe
from steering.recurrence import Recurrence


@dataclass(frozen=True)
class SemanticPulse:
    start: Tensor
    lag: Tensor
    width: int

    def fork(self, rows: Tensor) -> "SemanticPulse":
        return SemanticPulse(
            self.start.index_select(0, rows),
            self.lag.index_select(0, rows),
            self.width,
        )

    def propose(self, step: int, delays: Tensor) -> None:
        selected = delays.gt(0)
        self.start.masked_fill_(selected, step)
        self.lag.copy_(torch.where(selected, delays, self.lag))

    def cancel(self, step: int, accepted: Tensor) -> None:
        rejected = self.start.eq(step) & ~accepted
        self.start.masked_fill_(rejected, 0)
        self.lag.masked_fill_(rejected, 0)

    def strength(self, history: Recurrence) -> Tensor:
        remaining = (self.width - (history.step - self.start)).clamp(
            0, self.width
        )
        return torch.where(
            history.active & self.start.gt(0), remaining / self.width, 0.0
        )


@dataclass(frozen=True)
class EscapeState:
    buffer: Tensor
    streak: Tensor
    matches: Tensor
    anchor: Tensor
    count: Tensor
    pulse: SemanticPulse | None = None

    def fork(self, rows: Tensor) -> "EscapeState":
        return EscapeState(
            self.buffer.index_select(1, rows),
            self.streak.index_select(0, rows),
            self.matches.index_select(0, rows),
            self.anchor.index_select(0, rows),
            self.count.index_select(0, rows),
            self.pulse.fork(rows) if self.pulse is not None else None,
        )


@dataclass(frozen=True)
class Escape:
    fraction: float
    patience: int = 0
    min_matches: int = 0
    lazy: bool = False
    window: ClassVar[int] = 64

    def __post_init__(self) -> None:
        if not 0 < self.fraction <= 1:
            raise ValueError("Invalid escape fraction")
        if type(self.patience) is not int or (
            self.patience and self.patience < 12
        ):
            raise ValueError("Expected a complete repetition window")
        if type(self.min_matches) is not int or (
            self.min_matches and not 12 <= self.min_matches <= self.window
        ):
            raise ValueError("Invalid count of recent matches")

    @staticmethod
    def perpendicular(states: Tensor, direction: Tensor) -> Tensor:
        weights = (
            states @ direction
            if direction.ndim == 1
            else (states * direction).sum(1)
        )
        return states - weights[:, None] * direction

    def adjust(self, states: Tensor, echoes: Tensor, axis: Tensor) -> Tensor:
        direction = normalize(axis.float(), dim=-1)
        x = states.float()
        past = echoes.float()
        signal = self.perpendicular(x, direction)
        repeated = normalize(self.perpendicular(past, direction), dim=1)
        shared = (signal * repeated).sum(1).clamp_min(0)
        bound = self.fraction * signal.norm(dim=1)
        return (x - torch.minimum(shared, bound)[:, None] * repeated).to(
            states.dtype
        )

    @contextmanager
    def attach(
        self,
        block: nn.Module,
        history: Recurrence,
        axis: Tensor,
        probe: ImpactProbe | None = None,
        *,
        state: EscapeState | None = None,
        enabled: Tensor | None = None,
    ) -> Iterator[EscapeState]:
        if enabled is not None and (
            enabled.shape != history.active.shape
            or enabled.dtype != torch.bool
            or probe is not None
        ):
            raise ValueError(
                "Expected a boolean intervention mask without a probe"
            )
        rows = torch.arange(len(history.active), device=axis.device)
        capacity = max(history.horizon, history.span + 1)
        if state is None:
            initial = axis.new_zeros((capacity, len(rows), axis.size(-1)))
            pending = None
            if probe is not None and probe.pulse_width:
                pending = SemanticPulse(
                    torch.zeros_like(history.last),
                    torch.zeros_like(history.last),
                    probe.pulse_width,
                )
            state = EscapeState(
                initial,
                torch.zeros_like(history.last),
                torch.zeros_like(history.last),
                initial[0].float().clone(),
                torch.ones_like(history.last),
                pending,
            )
        pulse = state.pulse
        buffer, streak, matches = state.buffer, state.streak, state.matches
        anchor, count = state.anchor, state.count

        def edit(
            module: nn.Module, inputs: tuple[Tensor, ...], output: Tensor
        ) -> Tensor:
            if not history.step:
                if probe is not None:
                    probe.begin(output)
                if self.patience:
                    anchor.copy_(output[:, -1])
                return output
            if output.shape != (len(rows), 1, axis.size(-1)):
                raise ValueError("Expected one cached state per response")
            x = output[:, 0]
            lag = history.lag
            semantic = probe.scan(history) if probe is not None else None
            if pulse is not None and semantic is not None:
                pulse.propose(history.step, semantic)
            period = (
                lag
                if semantic is None
                else torch.where(semantic.gt(0), semantic, lag)
            )
            if pulse is not None:
                period = torch.where(pulse.lag.gt(0), pulse.lag, period)
            past = buffer[(history.step - period) % capacity, rows]
            if self.patience and history.step > history.span:
                clean = history.active & (
                    history.step - history.last > history.span
                )
                count.add_(clean)
                delayed = buffer[(history.step - history.span) % capacity]
                anchor.lerp_(delayed.float(), (clean / count)[:, None])
            buffer[history.step % capacity].copy_(x)
            streak.add_(1).masked_fill_((lag == 0) | ~history.active, 0)
            if self.min_matches:
                matches.add_(lag > 0)
                if history.step > self.window:
                    matches.sub_(
                        history.matches[-self.window - 1].gt(0).long()
                    )
                if history.step < self.window:
                    return output
            ready = streak >= (self.patience or 6)
            if self.min_matches:
                ready &= matches >= self.min_matches
            if semantic is not None:
                ready |= semantic.gt(0)
            weight = pulse.strength(history) if pulse is not None else None
            if pulse is not None and weight is not None:
                ready = torch.where(pulse.start.gt(0), weight.gt(0), ready)
            if enabled is not None:
                ready &= enabled
            if self.lazy and enabled is None and not ready.any():
                return output
            if self.patience:
                delta = self.adjust(
                    x.float() - anchor, past.float() - anchor, axis
                )
                adjusted = (anchor + delta).to(output.dtype)
            else:
                adjusted = self.adjust(x, past, axis)
            if pulse is not None and weight is not None:
                blended = torch.lerp(
                    x.float(), adjusted.float(), weight[:, None]
                ).to(x.dtype)
                adjusted = torch.where(
                    pulse.start.gt(0)[:, None], blended, adjusted
                )
            if probe is not None:
                ready = probe.select(
                    history, ready, streak, matches, x, adjusted, past, axis
                )
                if pulse is not None and semantic is not None:
                    pulse.cancel(history.step, ready)
            return torch.where(ready[:, None, None], adjusted[:, None], output)

        with block.register_forward_hook(edit):
            yield state
