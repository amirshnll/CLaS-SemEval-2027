import pytest
import torch

from steering.branches import Branches, ComparisonSet
from steering.pulses import Frame


def test_a_branch_checks_generated_prefixes_and_ignores_finished_rows() -> (
    None
):
    tokens = torch.tensor(
        [
            [3, 4, 5, 0],
            [3, 4, 6, 0],
            [3, 4, 7, 0],
            [8, 0, 0, 0],
            [8, 0, 0, 0],
            [8, 0, 0, 0],
        ]
    )
    assert Branches.active(tokens, 2, 3, {0}) == [0]
    assert Branches.active(tokens, 0, 3, {0}) == [0, 1]
    assert Branches.active(tokens[:, :2], 2, 3, {0}) == []
    tokens[1, 1] = 9
    with pytest.raises(ValueError):
        Branches.active(tokens, 2, 3, {0})
    with pytest.raises(ValueError):
        Branches.active(tokens[:4], 2, 3, {0})


def test_keep_matched_triplets_and_mask_readings_after_eos() -> None:
    tokens = torch.tensor([[2, 3, 7, 0], [2, 3, 0, 0], [2, 3, 8, 1]])
    margins = torch.arange(6).reshape(3, 2).float()
    frames = {
        step: Frame(torch.zeros(3, 5), torch.ones(3), margins, margins + 1)
        for step in (0, 2, 3)
    }
    logs = Branches.trace(tokens, frames, {0})
    assert logs[0][-1]["step"] == 3
    assert logs[1][-1]["step"] == 2
    assert logs[0][0]["downstream"] == [1, 2]
    assert logs[2][1]["after"] == [4, 5]
    frames[2].downstream = None
    with pytest.raises(ValueError):
        Branches.trace(tokens, frames, {0})


def test_only_identical_pre_action_features_can_enter_the_effect_table() -> (
    None
):
    states = torch.ones(6, 5)
    outcomes = torch.tensor(
        [[1.0, 0.0, 0.0], [0.2, 0.2, -0.1], [0.8, 0.4, -0.3]] * 2
    )
    sample = ComparisonSet.matched(states, outcomes, [1])
    assert sample.states.shape == (1, 5)
    assert sample.effects.shape == (1, 2, 3)
    assert torch.allclose(
        sample.effects, torch.tensor([[[-0.8, 0.2, -0.1], [-0.2, 0.4, -0.3]]])
    )
    states[4, 0] += 1
    with pytest.raises(ValueError):
        ComparisonSet.matched(states, outcomes, [1])
    with pytest.raises(ValueError):
        ComparisonSet.matched(states, outcomes, [0, 0])
