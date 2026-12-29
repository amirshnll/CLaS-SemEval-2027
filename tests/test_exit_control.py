from unittest.mock import Mock

import pytest
import torch

from steering.adaptive import Option
from steering.departure import ExitModel
from steering.exit_control import ExitController, ExitPolicy
from steering.recovery import Recovery
from steering.recurrence import Recurrence


def monitor() -> ExitController:
    table = torch.zeros(120, 2)
    table[1:50, 0] = 1.0
    table[50:100, 0] = -1.0
    weights = torch.zeros(9)
    weights[0] = -8
    return ExitController(ExitModel(table, weights), ExitPolicy(0.4))


def test_steering_responds_independently_to_the_generated_prefix() -> None:
    history = Recurrence(3, torch.device("cpu"), {0})
    controller = monitor()
    policy = Recovery(0.5)
    block = torch.nn.Identity()
    x = torch.zeros(3, 1, 1)
    with policy.stream(block, history, torch.ones(3, 1), controller):
        assert torch.equal(block(x), torch.ones_like(x))
        for i in range(1, 25):
            history.observe(torch.tensor([i, i + 50, 105 + i % 14]))
            result = block(x).flatten()
            if i < 8:
                assert result.tolist() == [1, 1, 1]
        assert result.tolist() == pytest.approx([0.2, 1.0, 0.5])
        history.observe(torch.tensor([0, 1, 103]))
        assert block(x).flatten().tolist() == [0, 1, 0.5]
        for j in range(2, 9):
            history.observe(torch.tensor([0, j, 105 + j]))
            block(x)
    a, b, _ = controller.readings()
    assert [r["step"] for r in a] == [8, 16, 24]
    assert b[2]["risk"] > 0.99
    assert b[3]["scale"] == pytest.approx(0.2)
    assert a[-1]["baseline"] == pytest.approx(0.5)
    assert not block._forward_hooks


def test_a_loop_suspends_forecast_boosts_and_respects_release() -> None:
    history = Recurrence(1, torch.device("cpu"), {0})
    controller = monitor()
    policy = Recovery(0.5, release=24)
    block = torch.nn.Identity()
    x = torch.zeros(1, 1, 1)
    with policy.stream(block, history, torch.ones(1, 1), controller):
        block(x)
        for i in range(24):
            history.observe(torch.tensor([55]))
            y = block(x)
        assert y.item() == 0
        assert controller.readings()[0][-1]["loop"]
        for i in range(1, 25):
            history.observe(torch.tensor([55 + i]))
            y = block(x)
            assert y.item() <= i / 24 + 1e-6
            if i < 8:
                assert y.item() == pytest.approx(0.5 * i / 24)
        assert y.item() == 1
    with policy.stream(block, history, torch.ones(1, 1), controller):
        history.reset()
        assert block(x).item() == 1
        assert controller.readings() == [[]]


def test_forecast_needs_continuous_steering() -> None:
    with pytest.raises(ValueError, match="continuous"):
        Recovery().generate(
            Mock(), Mock(), Option("base", 0, 1.0), 48, monitor()
        )


def test_invalid_forecast_thresholds_are_rejected() -> None:
    with pytest.raises(ValueError):
        ExitPolicy(preview=-1.0)
    with pytest.raises(ValueError):
        ExitPolicy(floor=0.4, preview=0.0)
    controller = ExitController(monitor().model, ExitPolicy(preview=0.0))
    assert controller.ahead is not None
    history = Recurrence(1, torch.device("cpu"), {0})
    for i in range(24):
        history.observe(torch.tensor([51 + i]))
    assert Recovery(0.35).scale(history, controller).item() == pytest.approx(
        0.35
    )
    for floor, low, high in [
        (-0.2, 0.1, 0.5),
        (1.2, 0.1, 0.5),
        (1.0, 0.5, 0.4),
        (0.5, 0.1, float("nan")),
    ]:
        with pytest.raises(ValueError):
            ExitPolicy(floor, low, high)
