from contextlib import nullcontext
from typing import cast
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


def test_semantic_cue_can_act_without_token_overlap_and_rejection_preserves_later_lexical_trigger() -> (
    None
):
    h = Recurrence(2, torch.device("cpu"), set())
    guard = Mock()
    effects = Mock()
    option = Option("stream", 16, 3.5)
    effects.options = (option,)
    outcomes = (Outcome(0.7, 0.6, 0.8, 0.95, 0.4),)
    choices = [Choice(option, outcomes)] * 2
    gate = GuidedProbe(
        torch.ones(2, 3, dtype=torch.bool), effects, choices, guard, "sw"
    )
    guard.memory.events = [[], []]
    guard.memory.scan.side_effect = lambda state: (
        torch.tensor([24, 24]) if state.step == 72 else None
    )
    effects.estimate.side_effect = lambda features, actions: JointEstimate(
        torch.tensor([[0.02, 0.0, 0.0, 0.2, 0.0, 1.0, 1.0]] * len(actions)),
        torch.ones(len(actions), dtype=torch.bool),
    )
    before = Reading(0.8, 0.98, "sw")
    after = Reading(0.81, 0.94, "sw")
    guard.compare.side_effect = [
        Comparison(before, after, False),
        Comparison(before, before, False),
        Comparison(before, after, False),
    ]
    preview = Mock()
    preview.capture.return_value = nullcontext()
    semantic = Forecast(
        Trajectory((1,) * 32, 0, False), Trajectory((2,) * 32, 0, False)
    )
    lexical = Forecast(Trajectory((3,) * 8, 4, False), Trajectory((4,) * 8, 1, False))
    preview.predict.side_effect = [[semantic, semantic], [lexical]]
    block = torch.nn.Identity()
    x = torch.tensor([[[1.0, 5.0]], [[1.0, 5.0]]])
    with (
        gate.compare(preview, Mock(), 1024),
        Escape(0.7, min_matches=16).attach(block, h, torch.tensor([1.0, 0.0]), gate),
    ):
        block(x.expand(-1, 3, -1))
        for i in range(72):
            h.observe(torch.tensor([i, i + 7]))
            y = block(x)
        assert not h.lag.any()
        assert not torch.equal(y[0], x[0])
        assert torch.equal(y[1], x[1])
        assert gate.step.tolist() == [72, 0]
        assert preview.predict.call_args_list[0].args[4] == 32
        for i in range(35):
            h.observe(torch.tensor([i + 72, 7]))
            y = block(x)
        assert not torch.equal(y[1], x[1])
    traces = gate.receipts()
    attempts = [cast(list[dict[str, object]], r["attempts"]) for r in traces]
    assert [len(rows) for rows in attempts] == [1, 2]
    assert attempts[1][0]["semantic"]
    assert not attempts[1][1]["semantic"]
    assert traces[1]["applied"]
    assert gate.preview is None
