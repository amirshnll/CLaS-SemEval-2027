from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from math import isfinite

import torch
from torch import Tensor, nn
from torch.nn.functional import normalize

from steering.calibration import Plan
from steering.controller import Controller
from steering.decoder import Runtime, Tokens
from steering.hooks import Edit
from steering.moments import Profiles
from steering.prefix import Prefix, PulseBatch
from steering.transition import Transition


@dataclass(frozen=True)
class Adjustment:
    source: Tensor
    target: Tensor

    def scale(self, states: Tensor) -> Tensor:
        if (
            states.ndim != 3
            or states.shape[1:] != self.source.shape
            or self.source.shape != self.target.shape
        ):
            raise ValueError("Incompatible template states")
        direction = self.target - self.source
        progress = ((states.float() - self.source) * direction).sum(
            (1, 2)
        ) / direction.square().sum().clamp_min(1e-8)
        return torch.clamp(
            torch.ones_like(progress) - progress * 0.65, 0.5, 1.35
        )


@dataclass(frozen=True)
class Option:
    method: str
    layer: int
    strength: float
    final: float = 1.0

    def __post_init__(self) -> None:
        if (
            self.method
            not in {"base", "scaled", "boundary", "stream", "fixed"}
            or self.layer < 0
            or min(self.final, self.strength) <= 0
            or not isfinite(self.final + self.strength)
        ):
            raise ValueError("Invalid intervention")

    @property
    def name(self) -> str:
        return f"{self.method}_{self.layer}_{self.strength:g}_{self.final:g}"


@dataclass(frozen=True)
class Correction:
    runtime: Runtime
    profiles: Profiles
    source: str
    target: str
    incumbent: Plan | Prefix

    @property
    def initial(self) -> Prefix:
        initial = (
            self.incumbent
            if isinstance(self.incumbent, Prefix)
            else self.incumbent.prefix
        )
        if initial is None:
            raise ValueError("An initial steering vector is required")
        return initial

    @staticmethod
    def modulate(batch: PulseBatch, factors: Tensor) -> PulseBatch:
        if factors.shape != (batch.vectors.size(0),):
            raise ValueError("Supply one strength per question")
        lead = (
            batch.lead * factors[:, None, None]
            if batch.lead is not None
            else None
        )
        return replace(
            batch, vectors=batch.vectors * factors[:, None], lead=lead
        )

    @staticmethod
    @contextmanager
    def stream(block: nn.Module, delta: Tensor) -> Iterator[None]:
        def edit(
            module: nn.Module, inputs: tuple[Tensor, ...], output: Tensor
        ) -> Tensor:
            if output.size(0) != delta.size(0):
                raise ValueError("Unexpected decoding batch")
            return output + delta[:, None, :].to(output.dtype)

        with block.register_forward_hook(edit):
            yield

    def axis(self, layer: int) -> Adjustment:
        states = self.profiles.boundary
        return Adjustment(
            states[self.profiles.index(self.source), layer],
            states[self.profiles.index(self.target), layer],
        )

    @torch.inference_mode()
    def gains(self, batch: Tokens, layers: set[int]) -> dict[int, Tensor]:
        width = self.profiles.boundary.size(2)
        if Transition.width(batch) < width:
            raise ValueError("Missing chat suffix")
        result: dict[int, Tensor] = {}
        decoder = self.runtime.decoder
        with ExitStack() as stack:
            for index in layers:

                def measure(
                    module: nn.Module,
                    inputs: tuple[Tensor, ...],
                    output: Tensor,
                    i: int = index,
                ) -> None:
                    result[i] = self.axis(i).scale(output[:, -width:])

                stack.enter_context(
                    decoder.layer(index).block.register_forward_hook(measure)
                )
            decoder.logits(batch)
        return result

    def prefix(self, option: Option) -> Prefix:
        if option.method in {"base", "scaled"}:
            if self.initial.layer != option.layer:
                raise ValueError("Base layer changed")
            return self.initial
        if option.method != "boundary":
            raise ValueError("Expected a prefix option")
        axis = self.axis(option.layer)
        return Transition(option.layer, axis.target - axis.source).prefix(
            option.strength, option.final
        )

    def difference(self, layer: int) -> Tensor:
        stats = self.profiles.residual
        direction = (
            stats[self.profiles.index(self.target), layer]
            - stats[self.profiles.index(self.source), layer]
        )
        return normalize(direction, dim=0)

    @contextmanager
    def apply(
        self, batch: Tokens, option: Option, gains: Tensor
    ) -> Iterator[None]:
        decoder = self.runtime.decoder
        block = decoder.layer(option.layer).block
        if gains.shape != (batch.ids.size(0),):
            raise ValueError("Mismatched question strengths")
        if option.method in {"stream", "fixed"}:
            if option.method == "fixed":
                gains = torch.ones_like(gains)
            delta = (
                gains[:, None]
                * self.difference(option.layer)
                * option.strength
            )
            with self.stream(block, delta):
                yield
            return
        if option.method == "base" and isinstance(self.incumbent, Plan):
            with self.incumbent.intervene(decoder, batch=batch):
                yield
            return
        initial = self.prefix(option)
        pulses = PulseBatch.paired(batch, [initial] * len(batch.ids))
        if option.method != "base":
            pulses = self.modulate(pulses, gains)
        with ExitStack() as stack:
            stack.enter_context(pulses.apply(block))
            if option.method == "scaled" and isinstance(self.incumbent, Plan):
                plan = self.incumbent
                control = Controller(
                    plan.actuator, plan.policy, skip=initial.steps
                )
                stack.enter_context(
                    Edit(decoder.layer(plan.index).block, control).apply()
                )
            yield

    @torch.inference_mode()
    def generate(
        self,
        batch: Tokens,
        option: Option,
        limit: int,
        known: dict[int, Tensor] | None = None,
    ) -> tuple[Tensor, Tensor]:
        if option.method in {"base", "fixed"}:
            gains = torch.ones(len(batch.ids), device=self.runtime.device)
        else:
            values = (
                known
                if known is not None
                else self.gains(batch, {option.layer})
            )
            gains = values[option.layer]
        with self.apply(batch, option, gains):
            output = self.runtime.decoder.generate(batch, limit)
        return output, gains
