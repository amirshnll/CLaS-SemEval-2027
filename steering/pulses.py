from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Protocol

import torch
from torch import Tensor, nn
from torch.nn.functional import normalize


@dataclass(frozen=True)
class LanguageSpace:
    centers: Tensor
    source: int
    target: int

    def __post_init__(self) -> None:
        if (
            self.centers.ndim != 2
            or len(self.centers) < 3
            or self.source == self.target
            or not 0 <= self.source < len(self.centers)
            or not 0 <= self.target < len(self.centers)
            or not torch.isfinite(self.centers).all()
            or self.direction.norm() < 0.99
        ):
            raise ValueError("Invalid language prototypes")

    @property
    def direction(self) -> Tensor:
        return normalize(
            (self.centers[self.target] - self.centers[self.source]).float(),
            dim=0,
        )

    def margins(self, states: Tensor) -> Tensor:
        scores = (
            normalize(states.float(), dim=-1)
            @ normalize(self.centers.float(), dim=1).T
        )
        source = scores[:, self.source]
        target = scores[:, self.target]
        others = scores.clone()
        others[:, [self.source, self.target]] = -torch.inf
        return torch.stack((target - source, target - others.amax(1)), 1)


class Schedule(Protocol):
    def observe(self, step: int) -> bool: ...
    def choose(self, step: int, features: Tensor) -> Tensor: ...


@dataclass(frozen=True)
class Pulse:
    start: int
    length: int
    factors: Tensor

    def __post_init__(self) -> None:
        if (
            self.start < 0
            or self.length < 1
            or self.factors.ndim != 1
            or not self.factors.numel()
            or not torch.isfinite(self.factors).all()
            or self.factors.min() < 0
            or self.factors.max() > 1.5
        ):
            raise ValueError("Invalid pulse")

    def observe(self, step: int) -> bool:
        return step in (0, self.start) or step - self.start - self.length in (
            0,
            1,
            8,
            32,
        )

    def choose(self, step: int, features: Tensor) -> Tensor:
        return (
            self.factors
            if step == self.start
            else torch.ones_like(self.factors)
        )


class Phases:
    def observe(self, step: int) -> bool:
        return step in (0, 1, 8, 32, 64, 128)

    def choose(self, step: int, features: Tensor) -> Tensor:
        if len(features) % 4:
            raise ValueError("Expected matched groups of four")
        weights = [0, 1, 0, 1] if step == 0 else [0, 0, 1, 1]
        return features.new_tensor(weights).repeat(len(features) // 4)


@dataclass
class Frame:
    features: Tensor
    scale: Tensor
    after: Tensor
    downstream: Tensor | None = None


class Intervention:
    def __init__(
        self,
        space: LanguageSpace,
        downstream: LanguageSpace,
        strengths: Tensor,
        schedule: Schedule,
    ) -> None:
        if (
            strengths.ndim != 1
            or not strengths.numel()
            or not torch.isfinite(strengths).all()
            or strengths.min() <= 0
        ):
            raise ValueError("Expected a positive strength for every prompt")
        self.space = space
        self.downstream = downstream
        self.updates = strengths.float()[:, None] * space.direction
        self.schedule = schedule
        self.frames: dict[int, Frame] = {}
        self.history: deque[Tensor] = deque(maxlen=16)
        self.step = -1
        self.scale = torch.ones_like(strengths)
        self.previous: Tensor | None = None

    def features(self, state: Tensor) -> Tensor:
        margins = self.space.margins(state)
        change = (
            torch.zeros_like(margins[:, 0])
            if self.previous is None
            else margins[:, 0] - self.previous
        )
        similarity = torch.zeros_like(change)
        if self.history:
            similarity = (
                (torch.stack(list(self.history), 1) * state[:, None, :])
                .sum(-1)
                .amax(1)
            )
        if self.previous is None:
            self.previous = margins[:, 0]
        return torch.cat(
            (
                margins,
                change[:, None],
                similarity[:, None],
                torch.full_like(change[:, None], self.step / 128),
            ),
            1,
        )

    def edit(
        self, block: nn.Module, inputs: tuple[Tensor, ...], output: Tensor
    ) -> Tensor:
        self.step += 1
        if (
            output.ndim != 3
            or len(output) != len(self.updates)
            or (self.step and output.size(1) != 1)
        ):
            raise ValueError(
                "Expected cached greedy generation with a stable batch"
            )
        state = normalize(output[:, -1].float(), dim=1)
        features = None
        if self.schedule.observe(self.step):
            features = self.features(state)
            self.scale = self.schedule.choose(self.step, features)
            if self.scale.shape != (len(output),):
                raise ValueError("Expected one multiplier per prompt")
        self.history.append(state)
        edited = output + (self.scale[:, None] * self.updates)[:, None, :].to(
            output.dtype
        )
        if features is not None:
            self.frames[self.step] = Frame(
                features, self.scale, self.space.margins(edited[:, -1])
            )
        return edited

    def read(
        self, block: nn.Module, inputs: tuple[Tensor, ...], output: Tensor
    ) -> None:
        if self.step in self.frames:
            self.frames[self.step].downstream = self.downstream.margins(
                output[:, -1]
            )

    @contextmanager
    def attach(self, block: nn.Module, later: nn.Module) -> Iterator[None]:
        if block is later:
            raise ValueError("Use a separate downstream layer")
        self.frames.clear()
        self.history.clear()
        self.scale = torch.ones_like(self.scale)
        self.previous = None
        self.step = -1
        with (
            block.register_forward_hook(self.edit),
            later.register_forward_hook(self.read),
        ):
            yield
