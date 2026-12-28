import pytest
import torch

from steering.branches import ComparisonSet
from steering.effects import EffectModel, Feedback


def sample() -> ComparisonSet:
    x = torch.zeros(40, 5)
    x[:20, 3] = 1.0
    effects = torch.zeros(40, 2, 3)
    effects[:20, 0, 0] = 0.5
    effects[20:, 1, 0] = 0.5
    return ComparisonSet(x, effects)


def test_same_language_margin_can_lead_to_opposite_interventions() -> None:
    data = sample()
    model = EffectModel.fit(data)
    states = data.states[[0, -1]]
    assert model.multipliers(states).tolist() == [0.5, 1.5]
    assert Feedback(model).choose(16, states).tolist() == [0.5, 1.5]
    assert Feedback(model).choose(24, states).tolist() == [1.0, 1.0]
    assert Feedback(model).observe(64)
    assert not Feedback(model).observe(19)
    copy = EffectModel.read(model.export(), torch.device("cpu"))
    assert torch.equal(copy.multipliers(states), model.multipliers(states))


def test_feedback_abstains_outside_support_or_on_predicted_damage() -> None:
    data = sample()
    states = data.states[[0, -1]]
    assert EffectModel.fit(data).multipliers(states + 10).tolist() == [1, 1]
    data.effects[:20, 0, 1] = -0.2
    data.effects[20:, 1, 2] = 0.4
    assert EffectModel.fit(data).multipliers(states).tolist() == [1, 1]
    data.effects.zero_()
    assert EffectModel.fit(data).multipliers(states).tolist() == [1, 1]


def test_fitting_rejects_nonfinite_or_insufficient_paired_outcomes() -> None:
    data = sample()
    with pytest.raises(ValueError):
        EffectModel.fit(ComparisonSet(data.states[:2], data.effects[:2]))
    data.effects[0, 0, 0] = float("nan")
    with pytest.raises(ValueError):
        EffectModel.fit(data)
    with pytest.raises(ValueError):
        EffectModel.read({"center": []}, torch.device("cpu"))
