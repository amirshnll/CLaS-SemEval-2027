from unittest.mock import Mock

import pytest
import torch

from steering.adaptive import Correction, Option
from steering.decoder import Runtime, Tokens
from steering.moments import Profiles
from steering.prefix import Prefix
from steering.recovery import Memory, Recovery
from steering.recurrence import Recurrence
from tests.models import TestModels


def test_phrase_correction_cannot_invert_weak_or_unrelated_features() -> None:
    history = Recurrence(3, torch.device("cpu"), set(), early=True)
    memory = Memory(
        history,
        torch.tensor([1.0, 0.0, 0.0]),
        0.8,
        stable=True,
        short_cycles=True,
    )
    for i in range(32):
        history.observe(torch.tensor([i % 16] * 3))
    assert history.lag.tolist() == [16, 16, 16]
    component = torch.tensor([[0.0, 10.0, 0.0]] * 3)
    current = torch.tensor(
        [[4.0, 1.0, 0.0], [3.0, -2.0, 1.0], [2.0, 0.0, 3.0]]
    )
    correction = memory.correction(component, current)
    assert 0 < correction[0, 1] < 1
    assert not correction[1:].any()
    assert not correction[:, 0].any()
    assert torch.isfinite(
        memory.correction(torch.zeros_like(component), current)
    ).all()


def test_early_contrast_spares_natural_repetitions() -> None:
    policy = Recovery(short_cycles=True)
    history = policy.history(3, torch.device("cpu"), {0})
    for i in range(6):
        history.observe(torch.tensor([7, i % 2 + 1, i + 1]))
    assert history.lag.tolist() == [1, 2, 0]
    assert policy.availability(history).tolist() == [0, 0, 1]
    assert not Recovery().history(1, torch.device("cpu"), set()).early
    with pytest.raises(ValueError):
        Recovery(short_cycles=Mock())


def test_cycle_correction_ramps_up_and_preserves_language_and_peers() -> None:
    h = Recurrence(3, torch.device("cpu"), {0}, early=True)
    memory = Memory(
        h, torch.tensor([1.0, 0.0]), 0.8, stable=True, short_cycles=True
    )
    block = torch.nn.Identity()
    x = torch.tensor([[[2.0, 5.0]]] * 3)
    with memory.attach(block) as state:
        block(torch.zeros_like(x))
        for i in range(8):
            h.observe(torch.tensor([9, 0 if i == 6 else 9, i + 1]))
            y = block(x)
            assert torch.equal(y[:, :, 0], x[:, :, 0])
            assert torch.equal(y[2], x[2])
            if i == 5:
                assert y[0, 0, 1].item() == pytest.approx(1.0)
        assert y[0, 0, 1].item() < 1
        assert torch.equal(y[1], x[1])
        rows = torch.tensor([2, 0, 0])
        branch = h.fork(rows)
        preview = Memory(
            branch, memory.axis, 0.8, stable=True, short_cycles=True
        )
        shadow = torch.nn.Identity()
        with preview.attach(shadow, state.fork(rows)):
            ids = torch.tensor([9, 9, 10])
            branch.observe(ids[rows])
            projected = shadow(x[rows])
            h.observe(ids)
            assert torch.equal(projected, block(x)[rows])
            assert torch.equal(projected[0], x[2])
        h.observe(torch.tensor([23, 1, 11]))
        assert torch.equal(block(x), x)


def test_repeated_states_are_corrected_only_perpendicular_to_language() -> (
    None
):
    history = Recurrence(2, torch.device("cpu"), {0}, span=2, horizon=4)
    memory = Memory(history, torch.tensor([1.0, 0.0, 0.0]), 0.8)
    block = torch.nn.Identity()
    x = torch.tensor([[[2.0, 2.0, 0.0]], [[3.0, 2.0, 0.0]]])
    with memory.attach(block):
        assert torch.equal(block(x), x)
        for token in [1, 2, 1]:
            history.observe(torch.tensor([token, token]))
            state = x if token == 2 else x * 0.25
            assert torch.equal(block(state), state)
        history.observe(torch.tensor([2, 4]))
        adjusted = block(x)
        assert torch.equal(adjusted[:, :, 0], x[:, :, 0])
        assert torch.equal(adjusted[1], x[1])
        assert 0 < adjusted[0, 0, 1] < x[0, 0, 1]
        assert x[0, 0, 1] == 2
    assert not block._forward_hooks
    assert history.events() == [[4], []]


def test_release_is_per_response_and_recovers_after_a_quiet_interval() -> None:
    history = Recurrence(2, torch.device("cpu"), {0}, span=3, horizon=6)
    policy = Recovery(sustain=0.5, contrast=0.8, release=8)
    assert policy.scale(history).tolist() == [1.0, 1.0]
    for i in range(1, 33):
        history.observe(torch.tensor([i, i]))
    assert policy.scale(history).tolist() == [0.5, 0.5]
    for i in range(33, 36):
        history.observe(torch.tensor([i - 3, i]))
    assert policy.scale(history).tolist() == [0.0, 0.5]
    for i in range(36, 40):
        history.observe(torch.tensor([i, i]))
    assert policy.scale(history).tolist() == [0.25, 0.5]
    for i in range(40, 44):
        history.observe(torch.tensor([i, i]))
    assert policy.scale(history).tolist() == [0.5, 0.5]
    assert history.events() == [[35], []]


@pytest.mark.parametrize("architecture", ["llama", "cohere2"])
def test_no_repeat_matches_standard_generation_and_releases_hooks(
    architecture: str,
) -> None:
    decoder = TestModels.decoder(architecture, 32)
    runtime = Runtime(decoder, Mock(), torch.device("cpu"))
    states = torch.randn(2, 2, 16)
    profiles = Profiles(
        ("de", "sw"),
        states,
        states,
        torch.zeros_like(states),
        states.unsqueeze(2),
        (4, 4),
    )
    runner = Correction(
        runtime, profiles, "de", "sw", Prefix(0, 1, torch.ones(16))
    )
    tokens = Tokens(
        torch.tensor([[1, 2, 3], [2, 1, 4]]),
        torch.ones(2, 3, dtype=torch.long),
    )
    for option in (Option("fixed", 1, 3.0), Option("base", 0, 1.0)):
        expected, gains = runner.generate(tokens, option, 6)
        run = Recovery().generate(runner, tokens, option, 6)
        assert torch.equal(run.tokens, expected)
        assert torch.equal(run.gains, gains)
        assert run.events == [[], []]
        assert not decoder.model.get_submodule(
            "model.embed_tokens"
        )._forward_pre_hooks
        assert not any(
            decoder.layer(i).block._forward_hooks for i in range(decoder.depth)
        )


def test_invalid_recovery_settings_are_rejected() -> None:
    for s, c, r in [
        (-0.2, 0.9, 12),
        (1.2, 0.8, 12),
        (1.0, float("nan"), 4),
        (0.5, 1.2, 8),
        (1.0, 0.7, -1),
    ]:
        with pytest.raises(ValueError):
            Recovery(s, c, r)


def test_stable_memory_does_not_learn_a_repeating_state_as_its_reference() -> (
    None
):
    history = Recurrence(2, torch.device("cpu"), {0}, span=3, horizon=5)
    memory = Memory(history, torch.tensor([1.0, 0.0]), 0.8, stable=True)
    block = torch.nn.Identity()
    with memory.attach(block):
        x = torch.tensor([[[7.0, 5.0]], [[7.0, 5.0]]])
        block(torch.tensor([[[0.0, 0.0]], [[0.0, 0.0]]]))
        for i in range(120):
            history.observe(torch.tensor([1, i + 1]))
            y = block(x)
            assert torch.equal(y[1], x[1])
            if i >= 3:
                assert y[0, 0, 1].item() == pytest.approx(1.0)
                assert y[0, 0, 0].item() == 7.0


def test_stable_reference_delays_updates_until_the_span_is_clear() -> None:
    history = Recurrence(1, torch.device("cpu"), {0}, span=2, horizon=4)
    memory = Memory(history, torch.tensor([1.0, 0.0]), 1.0, stable=True)
    block = torch.nn.Identity()
    with memory.attach(block):
        block(torch.tensor([[[8.0, 0.0]]]))
        for token in [1, 2, 3, 3, 3]:
            history.observe(torch.tensor([token]))
            y = block(torch.tensor([[[8.0, float(token)]]]))
        assert y[0, 0, 1].item() == pytest.approx(1.5)
