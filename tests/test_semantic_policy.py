from dataclasses import replace
from unittest.mock import Mock

import pytest
import torch

from steering.counterfactual import Forecast, Trajectory
from steering.future_guard import Comparison, Reading
from steering.recurrence import Recurrence
from steering.semantic_memory import SemanticMemory
from steering.semantic_policy import SemanticPolicy


def test_small_semantic_improvement_needs_independent_evidence() -> None:
    policy = SemanticPolicy()
    old = Reading(0.80, 0.978, "sw")
    new = Reading(0.798, 0.969, "sw")
    review = Comparison(old, new, False)
    before = Trajectory(tuple(range(24)), 6, False)
    after = Trajectory(tuple(range(24, 48)), 0, False)
    forecast = Forecast(before, after)
    assert not review.allows(forecast, "sw", semantic=True)
    assert policy.allows(review, forecast, "sw")
    assert not policy.allows(
        review, replace(forecast, control=replace(before, matches=0)), "sw"
    )
    assert not policy.allows(review, replace(forecast, treatment=before), "sw")
    assert not policy.allows(
        review,
        replace(forecast, treatment=replace(after, tokens=(1,) * 24)),
        "sw",
    )
    for item in [
        replace(review, lost_numbers=True),
        replace(review, treatment=replace(new, language="de")),
        replace(review, treatment=replace(new, meaning=0.75)),
    ]:
        assert not policy.allows(item, forecast, "sw")
    assert not policy.allows(
        review, replace(forecast, treatment=replace(after, ended=True)), "sw"
    )


def test_only_independent_passages_can_confirm_a_borderline_paraphrase() -> (
    None
):
    runtime, encoder = Mock(), Mock()
    runtime.decode.side_effect = [
        ["Turn off the light when leaving", "Turn off the light when leaving"],
        ["Switch off lights before you go", "Turn off the light when leaving"],
        ["Leave the room with lights off", "Leave the room with lights off"],
    ]
    encoder.encode.side_effect = [
        torch.tensor([[0.95, 0.31225]] * 2),
        torch.tensor([[0.95, -0.31225]] * 2),
        torch.tensor([[1.0, 0.0]] * 2),
    ]
    history = Recurrence(2, torch.device("cpu"), set())
    memory = SemanticMemory(runtime, encoder, 2, corroborate=True)
    for i in range(72):
        history.observe(torch.tensor([i, i + 70]))
        evidence = memory.scan(history)
        if i < 71:
            assert evidence is None
    assert evidence is not None and evidence[0] > 0 and evidence[1] == 0
    assert memory.events[0][0].similarity < 0.955


def test_semantic_probe_limits_are_bounded() -> None:
    with pytest.raises(ValueError):
        SemanticPolicy(attempts=0)
    with pytest.raises(ValueError):
        SemanticPolicy(spacing=8)
    with pytest.raises(ValueError):
        SemanticPolicy(pulse=30)
