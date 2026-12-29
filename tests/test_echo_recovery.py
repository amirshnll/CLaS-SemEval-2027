from unittest.mock import Mock, patch

import pytest
import torch

from steering.adaptive import Option
from steering.decoder import Decoder, Runtime, Tokens
from steering.directions import PairDirections
from steering.echo_control import EchoControl
from steering.escape import Escape, EscapeState
from steering.moments import Profiles
from steering.recovery import Continuation, Recovery
from steering.recurrence import Recurrence
from tests.models import TestModels


def example() -> tuple[PairDirections, Tokens, EchoControl]:
    runtime = Runtime(
        TestModels.decoder("llama", 32), Mock(), torch.device("cpu")
    )
    states = torch.randn(2, 2, 16)
    profiles = Profiles(
        ("de", "sw"),
        states,
        states,
        torch.zeros_like(states),
        states.unsqueeze(2),
        (5, 5),
    )
    pairs = PairDirections(runtime, profiles, (("de", "sw"), ("de", "sw")))
    ids = torch.tensor([[2, 3], [2, 3]])
    batch = Tokens(
        ids, torch.ones_like(ids), torch.tensor([[True, False]] * 2)
    )
    echo = EchoControl.build(
        0, torch.ones(16), pairs.difference(0), [0.8, 0.0]
    )
    return pairs, batch, echo


def test_recovery_only_edits_cached_states_on_enabled_rows() -> None:
    pairs, batch, echo = example()
    decoder = pairs.runtime.decoder
    tokens = torch.arange(137).remainder(12).add(1).expand(2, -1)
    option = Option("stream", 0, 1.0)

    def generate(data: Tokens, limit: int) -> torch.Tensor:
        assert data is batch and limit == 137
        embedding = decoder.model.get_submodule("model.embed_tokens")
        embedding(data.ids)
        block = decoder.layer(0).block
        assert block._forward_hooks
        with patch.object(block, "forward", side_effect=torch.nn.Identity()):
            for position in range(limit):
                stop = position + 1
                h = embedding(tokens[:, position:stop])
                block(h)
        return tokens

    with patch.object(Decoder, "generate", side_effect=generate):
        output = Recovery(contrast=0).generate(
            pairs, batch, option, 137, choices=[option, option], echo=echo
        )
    assert output.tokens is tokens
    assert echo.counts.tolist() == [9, 0]
    assert not any(
        m._forward_hooks or m._forward_pre_hooks
        for m in decoder.model.modules()
    )


def test_rollout_forks_the_echo_state_and_releases_hooks_after_failure() -> (
    None
):
    pairs, _, echo = example()
    decoder = pairs.runtime.decoder
    history = Recurrence(2, torch.device("cpu"), set())
    axis = pairs.difference(0)
    size = torch.zeros(2, dtype=torch.long)
    state = EscapeState(
        torch.zeros(128, 2, 16),
        size.clone(),
        size.clone(),
        torch.zeros(2, 16),
        size.clone(),
    )
    replay = Continuation(
        Recovery(), {}, None, Escape(0.7), axis, state, echo=echo
    )
    rows = torch.tensor([0, 0])
    branch = history.fork(rows)
    with patch.object(EchoControl, "fork", wraps=echo.fork) as fork:
        with (
            pytest.raises(RuntimeError, match="abort"),
            replay.resume(decoder, branch, rows),
        ):
            assert decoder.layer(0).block._forward_hooks
            raise RuntimeError("abort")
        fork.assert_called_once_with(rows)
    assert not decoder.layer(0).block._forward_hooks and not echo.counts.any()
