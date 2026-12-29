from typing import cast

import pytest
import torch
from torch import Tensor, nn

from steering.hooks import Edit, Layer, Patch, Recorder


class Block(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.mlp = nn.Module()
        self.mlp.down_proj = nn.Identity()
        self.self_attn = nn.Module()
        self.self_attn.o_proj = nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        return cast(
            Tensor,
            self.get_submodule("mlp.down_proj")(x * 2)
            + self.get_submodule("self_attn.o_proj")(x),
        )


class TestRecorder:
    def test_records_only_last_position_without_mutating_output(self) -> None:
        block = Block()
        x = torch.randn(2, 5, 4)
        recorder = Recorder(Layer(block, 2))
        with recorder.record():
            y = block(x)
        assert torch.equal(y, x * 3)
        assert torch.equal(recorder.sample.residual, y[:, -1])
        assert torch.equal(recorder.sample.neurons, x[:, -1] * 2)
        assert torch.equal(recorder.sample.heads, x[:, -1])
        assert not block._forward_hooks

    def test_releases_hooks_after_failure(self) -> None:
        block = Block()
        with pytest.raises(RuntimeError), Recorder(Layer(block, 2)).record():
            raise RuntimeError("interrupted")
        assert not block._forward_hooks
        assert not block.get_submodule("self_attn.o_proj")._forward_pre_hooks


class TestCausalPatch:
    def test_patch_only_selected_neuron_and_last_token(self) -> None:
        block = Block()
        x = torch.ones(2, 3, 4)
        with Patch(
            block.get_submodule("mlp.down_proj"),
            torch.tensor([1]),
            torch.zeros(2, 4),
        ).apply():
            result = block(x)
        assert result[0, -1].tolist() == [3.0, 1.0, 3.0, 3.0]
        assert torch.equal(result[:, :-1], 3 * x[:, :-1])

    def test_single_pulse_and_cleanup(self) -> None:
        block = Block()
        x = torch.ones(2, 3, 4)
        with Edit(
            block, lambda states: torch.ones_like(states), once=True
        ).apply():
            assert torch.equal(block(x)[:, -1], torch.full((2, 4), 4.0))
            assert torch.equal(block(x), 3 * x)
        assert torch.equal(block(x), 3 * x)
