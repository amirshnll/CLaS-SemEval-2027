from collections.abc import Iterator, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace

import torch
from torch import Tensor, nn
from torch.nn.functional import normalize

from steering.adaptive import Correction, Option
from steering.counterfactual import PairedRollout
from steering.decoder import Decoder, Tokens
from steering.directions import PairDirections
from steering.echo_control import EchoControl
from steering.escape import Escape, EscapeState
from steering.exit_control import ExitController
from steering.impact import ImpactProbe
from steering.neurons import NeuronSteering
from steering.phrase_guard import PhraseGuard
from steering.recurrence import Recurrence
from steering.token_control import TokenControl


@dataclass(frozen=True)
class MemoryState:
    buffer: Tensor
    average: Tensor
    counts: Tensor

    def fork(self, rows: Tensor) -> "MemoryState":
        return MemoryState(
            self.buffer.index_select(1, rows),
            self.average.index_select(0, rows),
            self.counts.index_select(0, rows),
        )


@dataclass(frozen=True)
class Memory:
    history: Recurrence
    axis: Tensor
    contrast: float
    stable: bool = False
    short_cycles: bool = False
    phrases: PhraseGuard | None = None

    def correction(self, component: Tensor, current: Tensor) -> Tensor:
        history = self.history
        if not self.short_cycles or history.step < 7:
            return self.contrast * component
        short = history.lag.gt(0) & history.lag.le(4)
        repeated = short & history.lag.eq(history.matches[-2])
        persistent = repeated & history.lag.eq(history.matches[-3])
        pressure = (repeated.float() + persistent.float()) * 0.5
        scale = self.contrast + (1.0 - self.contrast) * pressure
        energy = component.square().sum(1).clamp_min(1e-8)
        shared = ((component * current).sum(1) / energy).clamp(0, 1)
        weight = torch.where(short, scale, self.contrast * shared)
        return weight[:, None] * component

    @contextmanager
    def attach(
        self, block: nn.Module, state: MemoryState | None = None
    ) -> Iterator[MemoryState]:
        direction = normalize(self.axis.float(), dim=-1)
        history = self.history
        indices = torch.arange(len(history.active), device=direction.device)
        capacity = max(history.horizon, history.span + 1)
        if state is None:
            initial = direction.new_zeros(
                (capacity, len(indices), direction.size(-1))
            )
            state = MemoryState(
                initial,
                torch.zeros_like(initial[0]),
                direction.new_zeros(len(indices)),
            )
        buffer, average, counts = state.buffer, state.average, state.counts

        def edit(
            module: nn.Module, inputs: tuple[Tensor, ...], output: Tensor
        ) -> Tensor:
            if history.step == 0:
                if self.stable:
                    average.copy_(output[:, -1].float())
                return output
            if output.shape != (len(indices), 1, direction.size(-1)):
                raise ValueError("Expected one cached state per response")
            x = output[:, 0].float()
            delay = (
                self.phrases.delays(history)
                if self.phrases is not None
                else None
            )
            lag = (
                history.lag
                if delay is None
                else torch.where(delay > 0, delay, history.lag)
            )
            past = buffer[(history.step - lag) % capacity, indices]
            buffer[history.step % capacity].copy_(x)
            deviation = past - average
            component = Escape.perpendicular(deviation, direction)
            correction = self.correction(component, x - average)
            if self.phrases is not None and delay is not None:
                correction = torch.where(
                    (delay > 0)[:, None],
                    self.phrases.correction(component, x - average),
                    correction,
                )
            if self.stable:
                clear = (
                    history.step - history.last > history.span
                ) & history.active
                counts.add_(clear.float())
                rate = clear.float() / counts.clamp(1, 64)
                average.lerp_(
                    buffer[(history.step - history.span) % capacity],
                    rate[:, None],
                )
            else:
                average.lerp_(x, 1 / min(64, history.step))
            adjusted = x - correction
            return torch.where(
                (lag > 0)[:, None, None],
                adjusted[:, None].to(output.dtype),
                output,
            )

        with block.register_forward_hook(edit):
            yield state


@dataclass(frozen=True)
class Generation:
    tokens: Tensor
    gains: Tensor
    events: list[list[int]]


class StepScale:
    def __init__(self, policy: "Recovery", history: Recurrence) -> None:
        self.policy = policy
        self.history = history
        self.step = -1
        self.value: Tensor | None = None

    def read(self) -> Tensor:
        if self.step != self.history.step or self.value is None:
            self.value = self.policy.scale(self.history)
            self.step = self.history.step
        return self.value


@dataclass(frozen=True)
class Recovery:
    sustain: float = 1.0
    contrast: float = 0.8
    release: int = 24
    stable: bool = False
    escape: float = 0.0
    patience: int = 0
    min_matches: int = 0
    short_cycles: bool = False

    def __post_init__(self) -> None:
        if (
            not 0 <= self.sustain <= 1
            or not 0 <= self.contrast <= 1
            or not isinstance(self.release, int)
            or self.release < 0
            or not isinstance(self.stable, bool)
            or type(self.escape) not in {int, float}
            or not 0 <= self.escape <= 1
            or type(self.patience) is not int
            or type(self.min_matches) is not int
            or type(self.short_cycles) is not bool
            or (not self.escape and (self.patience or self.min_matches))
        ):
            raise ValueError("Invalid recovery settings")
        if self.escape:
            Escape(self.escape, self.patience, self.min_matches)

    def history(
        self,
        size: int,
        device: torch.device,
        stops: set[int],
        controller: ExitController | None = None,
    ) -> Recurrence:
        early = self.short_cycles or (
            controller is not None and controller.policy.early
        )
        return Recurrence(size, device, stops, early=early)

    def availability(self, history: Recurrence) -> Tensor:
        if self.release == 0:
            return torch.ones_like(history.last, dtype=torch.float32)
        recovery = ((history.step - history.last) / self.release).clamp(0, 1)
        return torch.where(history.last > 0, recovery, 1.0)

    def scale(
        self, history: Recurrence, controller: ExitController | None = None
    ) -> Tensor:
        fraction = min(1.0, max(0.0, (history.step - 8) / 16))
        level = 1.0 - fraction * (1.0 - self.sustain)
        available = self.availability(history)
        baseline = available * level
        if controller is None:
            return baseline
        return controller.adjust(history, baseline, available)

    @contextmanager
    def stream(
        self,
        block: nn.Module,
        history: Recurrence,
        update: Tensor,
        controller: ExitController | None = None,
        feedback: TokenControl | None = None,
        *,
        shared: StepScale | None = None,
    ) -> Iterator[None]:
        if shared is not None and (
            controller is not None
            or shared.history is not history
            or shared.policy is not self
        ):
            raise ValueError(
                "Shared scaling requires one policy and its active history"
            )

        def edit(
            module: nn.Module, inputs: tuple[Tensor, ...], output: Tensor
        ) -> Tensor:
            scale = (
                self.scale(history, controller)
                if shared is None
                else shared.read()
            )
            if feedback is not None:
                scale = feedback.adjust(history, output, update, scale)
            change = (scale[:, None] * update)[:, None]
            if (
                not history.step
                and feedback is not None
                and feedback.context is not None
            ):
                if feedback.context.shape != output.shape[:2]:
                    raise ValueError(
                        "Prompt activations and context weights disagree"
                    )
                change = change * feedback.context[:, :, None]
            return output + change.to(output.dtype)

        with block.register_forward_hook(edit):
            yield

    @torch.inference_mode()
    def generate(
        self,
        correction: Correction | PairDirections,
        batch: Tokens,
        option: Option,
        limit: int,
        controller: ExitController | None = None,
        probe: ImpactProbe | None = None,
        *,
        choices: Sequence[Option] | None = None,
        feedback: TokenControl | None = None,
        neurons: NeuronSteering | None = None,
        phrases: PhraseGuard | None = None,
        echo: EchoControl | None = None,
    ) -> Generation:
        if phrases is not None and not self.contrast:
            raise ValueError("Phrase feedback requires activation memory")
        if neurons is not None and (
            feedback is None or feedback.scale is not neurons.regulator.scale
        ):
            raise ValueError(
                "Neuron and residual feedback must share a regulator"
            )
        if feedback is not None and (
            controller is not None or option.method not in {"stream", "fixed"}
        ):
            raise ValueError("Token feedback requires continuous steering")
        if isinstance(correction, PairDirections) and (
            choices is None or controller is not None
        ):
            raise ValueError("Mixed batches require per-question choices")
        if probe is not None and not self.escape:
            raise ValueError(
                "Impact prediction requires a repetition intervention"
            )
        if controller is not None and not controller.policy.supports(
            option.method
        ):
            raise ValueError(
                "Expected continuous steering or a multi-token base forecast"
            )
        runtime = correction.runtime
        decoder = runtime.decoder
        if controller is not None:
            controller.prepare(decoder, batch.mask)
        config = decoder.model.generation_config
        eos = config.eos_token_id if config is not None else None
        stops = (
            set(eos if isinstance(eos, list) else [eos])
            if eos is not None
            else set()
        )
        history = self.history(
            len(batch.ids), runtime.device, stops, controller
        )
        gains = torch.ones(len(batch.ids), device=runtime.device)
        updates: dict[int, Tensor] = {}
        if choices is not None:
            if (
                len(choices) != len(batch.ids)
                or not choices
                or controller is not None
                or option.method != "stream"
                or any(
                    c.method != "stream"
                    or c.layer >= decoder.depth
                    or c.final != 1.0
                    for c in choices
                )
            ):
                raise ValueError(
                    "Expected one continuous steering choice per question"
                )
            layers = {c.layer for c in choices}
            factors = correction.gains(batch, layers)
            strength = gains.new_tensor([c.strength for c in choices])
            for index in sorted(layers):
                selected = torch.tensor(
                    [c.layer == index for c in choices], device=gains.device
                )
                gains = torch.where(selected, factors[index], gains)
                scale = torch.where(selected, factors[index], 0.0)
                updates[index] = (
                    scale[:, None]
                    * correction.difference(index)
                    * strength[:, None]
                )
        elif option.method not in {"base", "fixed"}:
            gains = correction.gains(batch, {option.layer})[option.layer]
        preview = None
        escape_layer = max(0, decoder.depth - 3)
        if echo is not None and (
            echo.layer > escape_layer or len(echo.shift) != len(batch.ids)
        ):
            raise ValueError(
                "Echo control must precede the forecast and match the batch"
            )
        if probe is not None and probe.horizon:
            if (
                controller is not None
                or option.method not in {"fixed", "stream"}
                or option.layer > escape_layer
                or any(index > escape_layer for index in updates)
            ):
                raise ValueError(
                    "The forecast needs continuous "
                    "steering before the intervention"
                )
            preview = PairedRollout(decoder, escape_layer, batch.mask)
        memory_state = None
        with ExitStack() as stack:
            if echo is not None:
                stack.enter_context(
                    echo.attach(decoder.layer(echo.layer).block, history)
                )
            stack.enter_context(
                history.track(
                    decoder.model.get_submodule("model.embed_tokens")
                )
            )
            if neurons is not None:
                stack.enter_context(neurons.attach(decoder, history))
            if option.method in {"fixed", "stream"}:
                if not updates:
                    updates[option.layer] = (
                        gains[:, None]
                        * correction.difference(option.layer)
                        * option.strength
                    )
                shared = StepScale(self, history) if len(updates) > 1 else None
                for index, update in updates.items():
                    stack.enter_context(
                        self.stream(
                            decoder.layer(index).block,
                            history,
                            update,
                            controller,
                            feedback,
                            shared=shared,
                        )
                    )
            else:
                if self.sustain != 1.0 or isinstance(
                    correction, PairDirections
                ):
                    raise ValueError("Tapering requires continuous steering")
                stack.enter_context(correction.apply(batch, option, gains))
            if self.contrast:
                layer = max(0, decoder.depth - 5)
                memory = Memory(
                    history,
                    correction.difference(layer),
                    self.contrast,
                    self.stable,
                    self.short_cycles,
                    phrases,
                )
                state = stack.enter_context(
                    memory.attach(decoder.layer(layer).block)
                )
                memory_state = (memory, state)
            if self.escape:
                axis = correction.difference(escape_layer)
                brake = Escape(
                    self.escape,
                    self.patience,
                    self.min_matches,
                    lazy=neurons is not None,
                )
                escape_state = stack.enter_context(
                    brake.attach(
                        decoder.layer(escape_layer).block,
                        history,
                        axis,
                        probe,
                    )
                )
                if preview is not None:
                    assert probe is not None and updates
                    continuation = Continuation(
                        self,
                        updates,
                        memory_state,
                        brake,
                        axis,
                        escape_state,
                        feedback,
                        neurons,
                        echo,
                    )
                    stack.enter_context(
                        probe.compare(preview, continuation.resume, limit)
                    )
            if controller is not None and controller.ahead is not None:
                ahead = controller.ahead
                axis = correction.difference(ahead.layer(decoder))
                stack.enter_context(ahead.observe(decoder, history, axis))
            tokens = decoder.generate(batch, limit)
        return Generation(tokens, gains, history.events())


@dataclass(frozen=True)
class Continuation:
    recovery: Recovery
    updates: dict[int, Tensor]
    memory: tuple[Memory, MemoryState] | None
    escape: Escape
    axis: Tensor
    state: EscapeState
    feedback: TokenControl | None = None
    neurons: NeuronSteering | None = None
    echo: EchoControl | None = None

    @contextmanager
    def resume(
        self, decoder: Decoder, history: Recurrence, rows: Tensor
    ) -> Iterator[None]:
        switches = (
            torch.arange(len(rows), device=rows.device).remainder(2).bool()
        )
        with ExitStack() as stack:
            if self.echo is not None:
                echo = self.echo.fork(rows)
                stack.enter_context(
                    echo.attach(decoder.layer(echo.layer).block, history)
                )
            feedback = (
                self.feedback.fork(rows) if self.feedback is not None else None
            )
            if self.neurons is not None:
                stack.enter_context(
                    self.neurons.attach(decoder, history, rows)
                )
            shared = (
                StepScale(self.recovery, history)
                if len(self.updates) > 1
                else None
            )
            for layer, update in self.updates.items():
                stack.enter_context(
                    self.recovery.stream(
                        decoder.layer(layer).block,
                        history,
                        update.index_select(0, rows),
                        feedback=feedback,
                        shared=shared,
                    )
                )
            if self.memory is not None:
                source, state = self.memory
                memory = replace(
                    source,
                    history=history,
                    phrases=source.phrases.fork(rows)
                    if source.phrases is not None
                    else None,
                    axis=source.axis
                    if source.axis.ndim == 1
                    else source.axis.index_select(0, rows),
                )
                block = decoder.layer(max(0, decoder.depth - 5)).block
                stack.enter_context(memory.attach(block, state.fork(rows)))
            stack.enter_context(
                self.escape.attach(
                    decoder.layer(max(0, decoder.depth - 3)).block,
                    history,
                    self.axis
                    if self.axis.ndim == 1
                    else self.axis.index_select(0, rows),
                    state=self.state.fork(rows),
                    enabled=switches,
                )
            )
            yield
