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


def test_explanations_distinguish_abstention_from_a_weaker_second_choice() -> (
    None
):
    data = sample()
    model = EffectModel.fit(data)
    states = data.states[[0, -1]]
    forecast = model.predict(torch.cat((states, states + 10)))
    assert forecast.reasons() == [
        ("selected", "small_gain"),
        ("small_gain", "selected"),
        ("outside_support", "outside_support"),
        ("outside_support", "outside_support"),
    ]
    assert forecast.choose().tolist() == [0.5, 1.5, 1.0, 1.0]
    data.effects[:, 0, 0] = 0.6
    data.effects[:, 1, 0] = 0.8
    assert EffectModel.fit(data).predict(states[:1]).reasons() == [
        ("lower_gain", "selected")
    ]


def test_feedback_explains_blocked_actions_without_changing_policy() -> None:
    data = sample()
    data.effects[:, :, 0] = 0.6
    data.effects[:, 0, 1] = -0.5
    data.effects[:, 1, 2] = 0.5
    blocked = EffectModel.fit(data).predict(data.states[:1])
    assert blocked.reasons() == [("meaning", "repetition")]
    assert blocked.choose().item() == 1.0
    data.effects[:, :, 1:] = 0
    uncertain = EffectModel.fit(data)
    uncertain.error.fill_(0.7)
    assert uncertain.predict(data.states[:1]).reasons() == [
        ("uncertain", "uncertain")
    ]
    assert uncertain.multipliers(data.states[:1]).item() == 1.0


def test_uncertainty_tracks_the_mean_gain_across_independent_questions() -> (
    None
):
    states = torch.zeros(84, 5)
    responses = torch.zeros(84, 2, 3)
    ids = torch.arange(28).repeat(3)
    rewards = torch.tensor([0.45, -0.15] * 14)
    responses[:, 0, 0] = rewards[ids]
    fitted = EffectModel.fit(ComparisonSet(states, responses, ids))
    expected = 1.65 * rewards.std().item() / 28**0.5
    predicted = fitted.predict(states[:1])
    assert predicted.error[0, 0].item() == pytest.approx(expected, abs=1e-5)
    assert predicted.choose().tolist() == [0.5]
    independent = EffectModel.fit(ComparisonSet(states, responses))
    assert independent.predict(states[:1]).error[0, 0] < predicted.error[0, 0]
    copy = EffectModel.read(fitted.export(), torch.device("cpu"))
    assert torch.allclose(copy.predict(states[:1]).error, predicted.error)


def test_sparse_states_get_wider_bounds_and_legacy_models_still_load() -> None:
    states = torch.zeros(40, 5)
    states[34:, 1] = 1
    responses = torch.zeros(40, 2, 3)
    responses[:, 0, 0] = torch.tensor([0.45, -0.15] * 20)
    model = EffectModel.fit(ComparisonSet(states, responses))
    forecast = model.predict(states[[0, -1]])
    assert forecast.error[0, 0] < forecast.error[1, 0]
    assert forecast.choose().tolist() == [0.5, 1.0]
    legacy = model.export() | {"error": [0.3, 0.3]}
    restored = EffectModel.read(legacy, torch.device("cpu"))
    assert restored.multipliers(states[:1]).tolist() == [1.0]


def test_effect_fit_rejects_too_few_distinct_or_invalid_question_ids() -> None:
    s = sample()
    for groups in (
        torch.arange(40) % 27,
        torch.arange(39),
        torch.arange(40).float(),
        torch.arange(40) - 1,
    ):
        with pytest.raises(ValueError):
            EffectModel.fit(ComparisonSet(s.states, s.effects, groups))
