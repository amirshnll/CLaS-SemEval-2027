from unittest.mock import Mock

import pytest
import torch

from steering.adaptive import Option
from steering.decoder import Tokens
from steering.escape import Escape
from steering.impact_pairs import PairedBatch, PairedProbe
from steering.recovery import Recovery
from steering.recurrence import Recurrence


def test_each_question_keeps_a_control_and_an_independent_treatment() -> None:
    ids = torch.tensor([[0, 1, 2], [4, 5, 6]])
    batch = Tokens(ids, ids.ne(0).long(), ids > 1)
    pairs = PairedBatch.duplicate(batch)
    assert pairs.ids.tolist() == [[0, 1, 2], [0, 1, 2], [4, 5, 6], [4, 5, 6]]
    assert torch.equal(pairs.mask, pairs.ids.ne(0))
    assert pairs.content is not None
    assert torch.equal(pairs.content, pairs.ids > 1)
    probe = PairedProbe(pairs.content)
    h = Recurrence(4, torch.device("cpu"), {0})
    block = torch.nn.Identity()
    state = torch.tensor([[[2.0, 4.0]]] * 4)
    with Escape(0.7, min_matches=16).attach(
        block, h, torch.tensor([1.0, 0.0]), probe
    ):
        block(state.expand(-1, 3, -1))
        for i in range(64):
            h.observe(torch.tensor([i + 10, i + 10, 1, 1]))
            changed = block(state)
        assert torch.equal(changed[:3], state[:3])
        assert changed[3, 0, 1].item() == pytest.approx(1.2)
        for _ in range(32):
            h.observe(torch.tensor([2, 2, 1, 3]))
            changed = block(state)
        assert changed[1, 0, 1].item() == pytest.approx(1.2)
        assert torch.equal(changed[0], state[0])
    rows = probe.records()
    assert [r.applied for r in rows] == [False, True, False, True]
    assert rows[0].step == rows[1].step > 64
    assert rows[2].step == rows[3].step == 64


def test_mismatched_triggers_or_prefixes_cannot_be_training_pairs() -> None:
    with pytest.raises(ValueError):
        PairedProbe(torch.ones(3, 2, dtype=torch.bool))
    probe = PairedProbe(torch.ones(2, 2, dtype=torch.bool))
    with pytest.raises(ValueError):
        probe.choose(torch.tensor([False, True]), torch.ones(1, 10))
    with pytest.raises(ValueError):
        PairedBatch.verify(torch.tensor([[1, 2, 3], [1, 4, 3]]), [2])
    with pytest.raises(ValueError):
        PairedBatch.verify(torch.tensor([[1, 2, 3], [1, 4, 3]]), [0])
    PairedBatch.verify(torch.tensor([[1, 2, 3], [1, 4, 3]]), [1])


def test_pair_collection_needs_one_question_per_pair_and_active_recovery() -> (
    None
):
    with pytest.raises(ValueError):
        PairedBatch(Mock(), Option("stream", 16, 3.5), Recovery())
    paired = PairedBatch(
        Mock(), Option("stream", 16, 3.5), Recovery(escape=0.7, min_matches=16)
    )
    with pytest.raises(ValueError):
        paired.generate(["Test", " test "])
    with pytest.raises(ValueError):
        PairedBatch.duplicate(Tokens(torch.ones(2, 2), torch.ones(2, 2)))
