from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn.functional import normalize

from steering.recurrence import Recurrence


@dataclass(frozen=True)
class Escape:
    fraction: float

    def __post_init__(self) -> None:
        if not 0 < self.fraction <= 1:
            raise ValueError("Invalid escape fraction")

    def adjust(self, states: Tensor, echoes: Tensor, axis: Tensor) -> Tensor:
        direction = normalize(axis.float(), dim=0)
        x = states.float()
        past = echoes.float()
        signal = x - (x @ direction)[:, None] * direction
        repeated = normalize(past - (past @ direction)[:, None] * direction, dim=1)
        shared = (signal * repeated).sum(1).clamp_min(0)
        bound = self.fraction * signal.norm(dim=1)
        return (x - torch.minimum(shared, bound)[:, None] * repeated).to(states.dtype)

    @contextmanager
    def attach(
        self, block: nn.Module, history: Recurrence, axis: Tensor
    ) -> Iterator[None]:
        rows = torch.arange(len(history.active), device=axis.device)
        buffer = axis.new_zeros((history.horizon, len(rows), len(axis)))
        streak = torch.zeros_like(history.last)

        def edit(
            module: nn.Module, inputs: tuple[Tensor, ...], output: Tensor
        ) -> Tensor:
            if not history.step:
                return output
            if output.shape != (len(rows), 1, len(axis)):
                raise ValueError("Expected one cached state per response")
            x = output[:, 0]
            lag = history.lag
            past = buffer[(history.step - lag) % history.horizon, rows]
            buffer[history.step % history.horizon].copy_(x)
            streak.add_(1).masked_fill_((lag == 0) | ~history.active, 0)
            adjusted = self.adjust(x, past, axis)
            return torch.where((streak >= 6)[:, None, None], adjusted[:, None], output)

        with block.register_forward_hook(edit):
            yield
