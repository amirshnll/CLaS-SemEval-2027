from dataclasses import replace
from unittest.mock import Mock

import pytest
import torch

from steering.counterfactual import Forecast, Trajectory
from steering.future_guard import Comparison, FutureGuard, Reading
from steering.semantic_memory import Passage, SemanticMemory


def test_rephrasing_reduces_echo_and_preserves_facts_and_language() -> None:
    a = Reading(0.84, 0.97, "sw")
    b = Reading(0.85, 0.90, "sw")
    pair = Forecast(
        Trajectory((1,) * 24, 0, False), Trajectory((2,) * 24, 0, False)
    )
    assert Comparison(a, b, False).allows(pair, "sw", semantic=True)
    assert not Comparison(a, b, False).allows(pair, "sw", semantic=False)
    assert not Comparison(a, a, False).allows(pair, "sw", semantic=True)
    for wrong in [
        replace(b, language="de"),
        replace(b, meaning=0.76),
        replace(b, echo=0.99),
    ]:
        assert not Comparison(a, wrong, False).allows(
            pair, "sw", semantic=True
        )
    assert not Comparison(a, b, True).allows(pair, "sw", semantic=True)
    ended = replace(pair, treatment=Trajectory((3, 99), 0, True))
    assert not Comparison(a, b, False).allows(ended, "sw", semantic=True)
    loop = replace(pair, control=replace(pair.control, matches=5))
    assert Comparison(a, b, False).allows(loop, "sw", semantic=False)
    assert not Comparison(a, replace(b, language="de"), False).allows(
        loop, "sw", semantic=False
    )


def test_score_branches_with_own_question_and_disjoint_memory() -> None:
    runtime, encoder, detector = Mock(), Mock(), Mock()
    memory = SemanticMemory(runtime, encoder, 2)
    memory.passages[1] = [
        Passage(24, ("old",), torch.tensor([0.0, 1.0])),
        Passage(72, ("recent",), torch.tensor([1.0, 0.0])),
    ]
    runtime.decode.side_effect = [
        ["use 30 minutes", "use some time"],
        ["control in target", "treatment in target"],
    ]
    encoder.encode.return_value = torch.eye(2)
    detector.identify.return_value = "sw"
    guard = FutureGuard(
        memory,
        detector,
        ["A different query", "Cook in 30 minutes"],
        torch.eye(2),
    )
    pair = Forecast(
        Trajectory((4,) * 8, 3, False), Trajectory((7,) * 8, 0, False)
    )
    record = guard.compare(1, 72, torch.arange(72), pair)
    assert record.lost_numbers
    assert record.control.meaning == pytest.approx(0.0)
    assert record.control.echo == pytest.approx(0.0)
    assert record.treatment.meaning == pytest.approx(1.0)
    assert record.treatment.echo == pytest.approx(1.0)
    assert runtime.decode.call_args_list[0].args[0].shape == (2, 24)
