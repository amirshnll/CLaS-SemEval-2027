from contextlib import nullcontext
from unittest.mock import Mock

import torch

from steering.adaptive import Option
from steering.counterfactual import Forecast, Trajectory
from steering.escape import Escape
from steering.future_guard import Comparison, Reading
from steering.guided_probe import GuidedProbe
from steering.joint_effect import JointEstimate
from steering.joint_policy import Choice, Outcome
from steering.recurrence import Recurrence
from steering.semantic_policy import SemanticPolicy


def probe() -> GuidedProbe:
    guard = Mock()
    effects = Mock()
    opt = Option("stream", 16, 3.5)
    effects.options = (opt,)
    effects.estimate.side_effect = lambda features, actions: JointEstimate(
        torch.zeros(len(actions), 7),
        torch.zeros(len(actions), dtype=torch.bool),
    )
    choice = Choice(opt, (Outcome(0.8, 0.19, 0.88, 0.9, 0.42),))
    guard.memory.events = [[]]
    guard.memory.scan.side_effect = lambda h: (
        torch.tensor([24]) if h.step % 24 == 0 else None
    )
    return GuidedProbe(
        torch.ones(1, 2, dtype=torch.bool),
        effects,
        [choice],
        guard,
        "sw",
        policy=SemanticPolicy(),
    )


def test_retry_after_an_identical_forecast_respects_cooldown_and_budget() -> (
    None
):
    gate = probe()
    h = Recurrence(1, torch.device("cpu"), set())
    preview = Mock()
    preview.capture.return_value = nullcontext()
    path = Trajectory(tuple(range(32)), 0, False)
    preview.predict.return_value = [Forecast(path, path)]
    reading = Reading(0.89, 0.97, "sw")
    guard = gate.guard
    assert isinstance(guard, Mock)
    guard.compare.return_value = Comparison(reading, reading, False)
    x = torch.tensor([[[1.0, 5.0]]])
    block = torch.nn.Identity()
    with (
        gate.compare(preview, Mock(), 1024),
        Escape(0.7, min_matches=16).attach(
            block, h, torch.tensor([1.0, 0.0]), gate
        ),
    ):
        block(x.expand(-1, 2, -1))
        for i in range(250):
            h.observe(torch.tensor([i]))
            assert torch.equal(block(x), x)
    assert [a.step for a in gate.attempts[0]] == [72, 120, 168]
    assert not gate.applied.any()
    gate.begin(x.expand(-1, 2, -1))
    assert gate.attempts == [[]]


def test_rejected_literal_edit_preserves_semantic_opportunity() -> None:
    gate = probe()
    h = Recurrence(1, torch.device("cpu"), set())
    preview = Mock()
    preview.capture.return_value = nullcontext()
    forecast = Forecast(
        Trajectory((1,) * 32, 7, False), Trajectory(tuple(range(32)), 0, False)
    )
    preview.predict.return_value = [forecast]
    guard = gate.guard
    assert isinstance(guard, Mock)
    guard.compare.return_value = Comparison(
        Reading(0.86, 0.979, "sw"), Reading(0.86, 0.971, "sw"), False
    )
    x = torch.tensor([[[1.0, 5.0]]])
    block = torch.nn.Identity()
    with (
        gate.compare(preview, Mock(), 1024),
        Escape(0.7, min_matches=16).attach(
            block, h, torch.tensor([1.0, 0.0]), gate
        ),
    ):
        block(x.expand(-1, 2, -1))
        edited = []
        for i in range(110):
            h.observe(torch.tensor([3 if i < 78 else i]))
            if not torch.equal(block(x), x):
                edited.append(h.step)
    assert edited == [96, 97, 98, 99]
    assert [(a.semantic, a.applied) for a in gate.attempts[0]] == [
        (False, False),
        (True, True),
    ]
    assert gate.records()[0].step == 96


def test_full_horizon_includes_numbers_at_the_end_of_a_long_prediction() -> (
    None
):
    from steering.future_guard import FutureGuard
    from steering.semantic_memory import SemanticMemory

    rt, encoder, detector = Mock(), Mock(), Mock()
    rt.decode.side_effect = lambda tokens: [
        "wait 30 minutes" if 30 in row.tolist() else "wait briefly"
        for row in tokens
    ]
    encoder.encode.return_value = torch.eye(2)
    detector.identify.return_value = "sw"
    memory = SemanticMemory(rt, encoder, 1)
    guard = FutureGuard(
        memory,
        detector,
        ["wait 30 minutes"],
        torch.ones(1, 2),
        full_window=True,
    )
    pair = Forecast(
        Trajectory((7,) * 31 + (30,), 1, False),
        Trajectory((7,) * 32, 0, False),
    )
    result = guard.compare(0, 96, torch.zeros(96, dtype=torch.long), pair)
    assert result.lost_numbers
