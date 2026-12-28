from dataclasses import replace

import pytest
import torch

from steering.impact import Intervention
from steering.meaning import Fidelity
from steering.ranking import Assessment
from steering.response_effect import Estimate, Observation, ResponseEffect


def sample(index: int, good: bool = True) -> Observation:
    before = Assessment(True, Fidelity(0.85, 0.02, 0.0, 0.75, False))
    after = Assessment(True, Fidelity(0.88 if good else 0.80, 0.04, 0.0, 0.5, False))
    point = Intervention(200, (0.2, 1.0 if good else -1.0) + (0.0,) * 8, False)
    return Observation.paired(f"frage {index}", point, before, after, 0, 0)


def test_paired_targets_separate_repetition_from_meaning_and_graded_quality() -> None:
    row = sample(1)
    assert row.effects == pytest.approx((0.03, 0.0, 0.0, 0.25, 0.0))
    before = Assessment(True, Fidelity(0.86, 0.01, 0.25, 0.3, False))
    after = Assessment(False, Fidelity(0.75, -0.1, 0.5, 0.75, False))
    point = Intervention(200, row.features, False)
    assert Observation.paired(
        "other", point, before, after, -1, 1
    ).effects == pytest.approx((-0.11, -1.0, 1.0, -0.45, 1.0))
    for invalid in [replace(point, applied=True), replace(point, step=0)]:
        with pytest.raises(ValueError):
            Observation.paired("new", invalid, before, after, 1, 1)
    with pytest.raises(ValueError):
        Observation.paired("new", point, before, after, -3, 1)


def test_nearby_questions_predict_opposite_semantic_effects_at_equal_repetition_gain() -> (
    None
):
    rows = [sample(i, i < 15) for i in range(30)]
    model = ResponseEffect.fit(rows)
    features = torch.tensor([rows[1].features, rows[20].features])
    forecast = model.estimate(features)
    assert forecast.effects[:, 0].tolist() == pytest.approx([0.03, -0.05])
    assert forecast.effects[:, 3].tolist() == pytest.approx([0.25, 0.25])
    assert model.allow(features).tolist() == [True, False]
    far = features.clone()
    far[:, 1] = 100.0
    assert not model.allow(far).any()
    assert model.allow(features.flip(0)).tolist() == [False, True]


def test_gate_vetoes_predicted_quality_loss_and_inadequate_support() -> None:
    values = torch.tensor(
        [
            [0.02, 0.0, 0.0, 0.1, 0.0],
            [-0.01, 1.0, 1.0, 0.4, 0.0],
            [0.03, -0.2, 0.0, 0.5, 0.0],
            [0.03, 0.0, -0.2, 0.5, 0.0],
            [0.01, 1.0, 0.0, -0.2, 0.0],
            [0.01, 1.0, 1.0, 0.3, 0.6],
            [0.01, 1.0, 1.0, 0.3, 0.0],
        ]
    )
    forecast = Estimate(values, torch.tensor([True] * 6 + [False]))
    assert forecast.allow().tolist() == [True] + [False] * 6


def test_repeated_questions_missing_features_and_nonfinite_observations_are_rejected() -> (
    None
):
    rows = [sample(i) for i in range(28)]
    with pytest.raises(ValueError):
        ResponseEffect.fit(rows[:-1])
    with pytest.raises(ValueError):
        ResponseEffect.fit(
            rows
            + [
                Observation.paired(
                    "  FRAGE  3 ",
                    Intervention(200, rows[0].features, False),
                    Assessment(True, Fidelity(0.8, 0.02, 0.0, 0.7, False)),
                    Assessment(True, Fidelity(0.8, 0.02, 0.0, 0.55, False)),
                    0,
                    0,
                )
            ]
        )
    for features in [(1.0,), (float("nan"),) * 10]:
        with pytest.raises(ValueError):
            ResponseEffect.fit(rows[:-1] + [replace(rows[-1], features=features)])
    model = ResponseEffect.fit(rows)
    with pytest.raises(ValueError):
        model.estimate(torch.ones(1, 9))
    with pytest.raises(ValueError):
        model.allow(torch.full((2, 10), float("nan")))
