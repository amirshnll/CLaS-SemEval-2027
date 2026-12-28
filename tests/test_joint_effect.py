import json
from dataclasses import replace

import pytest
import torch

from steering.impact_plan import ImpactPlan
from steering.joint_effect import Adaptation, Label
from tests.test_impact_plan import trained
from tests.test_joint_policy import study
from tests.test_response_effect import sample


def plan() -> ImpactPlan:
    data = study()
    rows = tuple(sample(i) for i in range(300))
    settings = data.options
    labels = tuple(
        Label(o, r, True, j == 0) for j, o in enumerate(settings[:2]) for r in rows
    )
    return replace(
        trained(),
        rows=rows,
        questions=tuple(r.question for r in rows)
        + tuple(r.question for r in data.trials),
        option=settings[0],
        horizon=8,
        adaptation=Adaptation(data, labels),
    )


def test_identical_repetition_and_quality_predictions_can_have_opposite_language_effects() -> (
    None
):
    config = plan()
    adaptive = config.adaptation
    assert adaptive is not None
    rule = adaptive.effects(config.build(torch.device("cpu"), ["reserved"]))
    features = torch.tensor([config.rows[0].features] * 3)
    result = rule.estimate(features, adaptive.study.options)
    assert result.allow().tolist() == [True, False, False]
    assert result.supported.tolist() == [True, True, False]
    assert result.effects[:2, 5:].tolist() == [[1.0, 1.0], [1.0, 0.0]]
    assert result.effects[0, :5].tolist() == pytest.approx(config.rows[0].effects)
    assert not rule.estimate(features + 100, adaptive.study.options).allow().any()


def test_calibration_roundtrip_checks_question_boundaries_and_action_identity() -> None:
    config = plan()
    assert config.adaptation is not None
    record = json.loads(json.dumps(config.route()))["impact"]
    loaded = ImpactPlan.read(record, config.identity)
    assert loaded == config
    with pytest.raises(ValueError, match="overlap"):
        loaded.build(torch.device("cpu"), ["TEST  0"])
    with pytest.raises(ValueError):
        replace(config, questions=config.questions[:300])
    with pytest.raises(ValueError):
        replace(config, option=config.adaptation.study.options[1])
    with pytest.raises(ValueError):
        replace(config, horizon=0)
    with pytest.raises(ValueError):
        replace(config.adaptation, labels=config.adaptation.labels * 2)
    with pytest.raises(ValueError):
        ImpactPlan.read(record | {"adaptation": {}}, config.identity)
    record["adaptation"]["labels"][0]["after"] = 1
    with pytest.raises(ValueError):
        ImpactPlan.read(record, config.identity)
