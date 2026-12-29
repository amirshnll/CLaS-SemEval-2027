from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass

from torch import Tensor, nn


@dataclass(frozen=True)
class Layer:
    block: nn.Module
    head_count: int

    @property
    def neurons(self) -> nn.Module:
        return self.block.get_submodule("mlp.down_proj")

    @property
    def attention(self) -> nn.Module:
        return self.block.get_submodule("self_attn.o_proj")


@dataclass(frozen=True)
class Sample:
    neurons: Tensor
    heads: Tensor
    residual: Tensor


class Recorder:
    def __init__(self, layer: Layer) -> None:
        self.layer = layer
        self._values: dict[str, Tensor] = {}

    def _neurons(self, module: nn.Module, inputs: tuple[Tensor, ...]) -> None:
        self._values["neurons"] = inputs[0][:, -1].detach().float().clone()

    def _heads(self, module: nn.Module, inputs: tuple[Tensor, ...]) -> None:
        self._values["heads"] = inputs[0][:, -1].detach().float().clone()

    def _residual(
        self, module: nn.Module, inputs: tuple[Tensor, ...], output: Tensor
    ) -> None:
        self._values["residual"] = output[:, -1].detach().float().clone()

    @property
    def sample(self) -> Sample:
        return Sample(
            self._values["neurons"],
            self._values["heads"],
            self._values["residual"],
        )

    @contextmanager
    def record(self) -> Iterator[None]:
        self._values.clear()
        with ExitStack() as stack:
            stack.enter_context(
                self.layer.neurons.register_forward_pre_hook(self._neurons)
            )
            stack.enter_context(
                self.layer.attention.register_forward_pre_hook(self._heads)
            )
            stack.enter_context(
                self.layer.block.register_forward_hook(self._residual)
            )
            yield


@dataclass(frozen=True)
class Patch:
    module: nn.Module
    indices: Tensor
    donor: Tensor

    def _replace(
        self, module: nn.Module, inputs: tuple[Tensor, ...]
    ) -> tuple[Tensor, ...]:
        values = inputs[0].clone()
        values[:, -1, self.indices] = self.donor[:, self.indices].to(
            values.dtype
        )
        return (values, *inputs[1:])

    @contextmanager
    def apply(self) -> Iterator[None]:
        with self.module.register_forward_pre_hook(self._replace):
            yield


@dataclass(frozen=True)
class Edit:
    module: nn.Module
    update: Callable[[Tensor], Tensor]
    once: bool = False

    @contextmanager
    def apply(self) -> Iterator[None]:
        used = False

        def edit(
            module: nn.Module, inputs: tuple[Tensor, ...], output: Tensor
        ) -> Tensor:
            nonlocal used
            if self.once and used:
                return output
            used = True
            change = self.update(output[:, -1].float())
            result = output.clone()
            result[:, -1] += change.to(output.dtype)
            return result

        with self.module.register_forward_hook(edit):
            yield
