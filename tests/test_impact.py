from unittest.mock import Mock

import pytest
import torch

from steering.escape import Escape
from steering.impact import ImpactProbe
from steering.recurrence import Recurrence


def test_observe_only_the_first_eligible_decision_before_edits() -> None:
    h = Recurrence(3, torch.device("cpu"), {0})
    block = torch.nn.Identity()
    mask = torch.tensor([[False, True], [False, True], [False, True]])
    prefill = torch.tensor([[[100.0, 0.0, 0.0], [0.0, 0.0, 4.0]]] * 3)
    state = torch.tensor([[[2.0, 4.0, 0.0]]] * 3)
    direction = torch.tensor([1.0, 0.0, 0.0])
    rule = Mock()
    rule.allow.return_value = torch.tensor([True, False])
    probe = ImpactProbe(mask, rule)
    with Escape(0.7, min_matches=16).attach(block, h, direction, probe):
        assert torch.equal(block(prefill), prefill)
        for i in range(63):
            h.observe(torch.tensor([2, 3, i + 4]))
            assert torch.equal(block(state), state)
        rule.allow.assert_not_called()
        h.observe(torch.tensor([2, 3, 0]))
        changed = block(state)
        assert changed[0, 0].tolist() == pytest.approx([2.0, 1.2, 0.0])
        assert torch.equal(changed[1:], state[1:])
        before = probe.records()
        assert [x.step for x in before] == [64, 64, 0]
        assert [x.applied for x in before] == [True, False, False]
        assert before[0].features == before[1].features
        assert before[0].features[5] == 0.0
        assert before[2].features == ()
        for _ in range(40):
            h.observe(torch.tensor([2, 3, 0]))
            assert torch.equal(block(state), changed)
        rule.allow.assert_called_once()
        assert probe.records() == before
        h.observe(torch.tensor([6, 7, 0]))
        assert torch.equal(block(state), state)
    assert not block._forward_hooks


def test_audit_preserves_tokens_and_resets_history() -> None:
    probe = ImpactProbe(torch.tensor([[True, False]]))
    h = Recurrence(1, torch.device("cpu"), set())
    block = torch.nn.Identity()
    state = torch.tensor([[[3.0, 4.0]]])
    with Escape(0.7, min_matches=16).attach(
        block, h, torch.tensor([1.0, 0.0]), probe
    ):
        block(torch.tensor([[[3.0, 4.0], [90.0, 20.0]]]))
        for _ in range(66):
            h.observe(torch.tensor([7]))
            assert torch.equal(block(state), state)
    item = probe.records()[0]
    assert item.step == 64 and not item.applied
    assert item.features[5] == pytest.approx(1.0)
    assert item.features[6] < 0
    assert len(item.features) == 10
    h.reset()
    with Escape(0.7, min_matches=16).attach(
        block, h, torch.tensor([1.0, 0.0]), probe
    ):
        block(torch.tensor([[[3.0, 4.0], [90.0, 20.0]]]))
        assert probe.records()[0].step == 0


def test_probe_rejects_an_empty_question_or_a_rule_with_misaligned_rows() -> (
    None
):
    with pytest.raises(ValueError):
        ImpactProbe(torch.tensor([[False, False]]))
    rule = Mock()
    rule.allow.return_value = torch.tensor([True, False])
    probe = ImpactProbe(torch.tensor([[True]]), rule)
    h = Recurrence(1, torch.device("cpu"), set())
    block = torch.nn.Identity()
    state = torch.tensor([[[3.0, 4.0]]])
    with (
        pytest.raises(ValueError, match="decision"),
        Escape(0.7, min_matches=16).attach(
            block, h, torch.tensor([1.0, 0.0]), probe
        ),
    ):
        block(state)
        for _ in range(64):
            h.observe(torch.tensor([3]))
            block(state)
