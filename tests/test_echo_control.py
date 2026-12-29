import pytest
import torch

from steering.echo_control import EchoControl
from steering.recurrence import Recurrence


def controller() -> EchoControl:
    axes = torch.tensor([[2.0, 0.0], [1.0, 0.0], [1.0, 0.0]])
    return EchoControl.build(
        4, torch.tensor([2.0, 1.0]), axes, [0.5, 0.0, 1.0]
    )


def test_echo_pressure_is_local_and_preserves_language_and_the_opening() -> (
    None
):
    h = Recurrence(3, torch.device("cpu"), {0})
    layer = torch.nn.Identity()
    control = controller()
    states = torch.ones(3, 1, 2, dtype=torch.float16)
    with control.attach(layer, h):
        assert torch.equal(
            layer(states.expand(-1, 8, -1)), states.expand(-1, 8, -1)
        )
        for i in range(160):
            h.observe(torch.tensor([i % 9 + 1, i % 9 + 1, i + 1]))
            updated = layer(states)
            if i < 128:
                assert torch.equal(updated, states)
        assert torch.equal(updated[:, :, 0], states[:, :, 0])
        assert torch.equal(updated[1:], states[1:])
        assert updated[0, 0, 1] == 1.5
        assert torch.equal(states, torch.ones_like(states))
        assert control.counts.tolist() == [32, 0, 0]
        h.observe(torch.tensor([0, 2, 162]))
        assert torch.equal(layer(states), states)
    assert not layer._forward_hooks


def test_pressure_tracks_early_partial_echoes_and_recovery() -> None:
    h = Recurrence(3, torch.device("cpu"), set())
    control = controller()
    for i in range(128):
        h.observe(torch.tensor([i + 1] * 3))
        control.observe(h)
    for i in range(10):
        h.observe(torch.tensor([80 + i, 80 + i, 129 + i]))
        strength = control.observe(h)
    assert h.events() == [[], [], []]
    assert 0 < strength[0] <= 1
    assert not strength[2]
    for i in range(100):
        h.observe(torch.tensor([201 + i] * 3))
        strength = control.observe(h)
    assert not strength.any()


def test_preview_isolated_from_live_pressure_and_intervention_counts() -> None:
    h = Recurrence(3, torch.device("cpu"), set())
    control = controller()
    for i in range(135):
        h.observe(torch.tensor([i % 17, i, i % 8]))
        control.observe(h)
    rows = torch.tensor([1, 2, 2, 0])
    branch = control.fork(rows)
    preview = h.fork(rows)
    saved = control.pressure.clone()
    assert torch.equal(branch.pressure, saved[rows])
    assert torch.equal(branch.shift, control.shift[rows])
    block = torch.nn.Identity()
    with branch.attach(block, preview):
        preview.observe(torch.tensor([136, 8, 8, 16]))
        block(torch.zeros(4, 1, 2))
    assert branch.counts.tolist() == [0, 1, 1, 1]
    assert torch.equal(control.pressure, saved)
    assert not control.counts.any()


def test_invalid_shifts_are_rejected() -> None:
    for strength in [[-0.1], [float("nan")], [1.0, 1.0]]:
        with pytest.raises(ValueError):
            EchoControl.build(1, torch.ones(3), torch.ones(1, 3), strength)
    with pytest.raises(ValueError):
        EchoControl.build(1, torch.ones(2), torch.ones(1, 3), [1.0])
