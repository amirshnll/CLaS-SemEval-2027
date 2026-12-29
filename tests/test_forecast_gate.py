import json
from dataclasses import replace
from unittest.mock import Mock, patch

import pytest
import torch

from steering.adaptive import Option
from steering.counterfactual import Forecast, PairedRollout, Trajectory
from steering.decoder import Tokens
from steering.impact import ImpactProbe, Intervention
from steering.impact_plan import ImpactPlan
from steering.recovery import Recovery
from tests.models import TestModels
from tests.test_impact_plan import trained
from tests.test_response_effect import sample


def run_loop(limit: int) -> list[Intervention]:
    decoder = TestModels.decoder("llama", 32)
    assert decoder.model.generation_config is not None
    decoder.model.generation_config.eos_token_id = None
    with torch.no_grad():
        decoder.model.get_submodule("lm_head").get_parameter("weight").zero_()
    correction = Mock()
    correction.runtime.decoder = decoder
    correction.runtime.device = torch.device("cpu")
    correction.difference.return_value = torch.ones(16)
    ids = torch.tensor([[0, 4, 5], [2, 4, 6]])
    tokens = Tokens(ids, ids.ne(0).long(), ids > 0)
    rule = Mock()
    rule.allow.return_value = torch.tensor([True, False])
    probe = ImpactProbe(ids > 0, rule, horizon=8)
    recovery = Recovery(0.35, 0.8, 24, True, 0.7, min_matches=16)
    result = recovery.generate(
        correction, tokens, Option("fixed", 0, 0.7), limit, probe=probe
    )
    assert result.tokens.shape == (2, limit)
    assert not result.tokens.any()
    rule.allow.assert_called_once()
    assert all(
        not m._forward_hooks and not m._forward_pre_hooks
        for m in decoder.model.modules()
    )
    return probe.records()


def test_veto_an_unchanged_loop_and_record_both_paths_before_committing() -> (
    None
):
    for row in run_loop(80):
        assert row.step == 64 and not row.applied
        assert row.forecast is not None
        assert (
            row.forecast.control
            == row.forecast.treatment
            == Trajectory((0,) * 8, 8, False)
        )
    last = run_loop(67)[0]
    assert last.forecast is not None and len(last.forecast.control.tokens) == 3
    short = run_loop(65)[0]
    assert not short.applied and short.forecast is None


def test_a_better_forecast_cannot_override_a_quality_veto() -> None:
    good = Forecast(
        Trajectory((0,) * 8, 8, False), Trajectory(tuple(range(8)), 1, False)
    )
    with patch.object(
        PairedRollout, "predict", return_value=[good, good]
    ) as predict:
        a, b = run_loop(80)
        predict.assert_called_once()
        assert a.forecast == b.forecast == good
        assert a.applied and not b.applied


def test_forecasts_require_300_real_pairs_and_keep_legacy_settings() -> None:
    prior = trained()
    legacy = json.loads(json.dumps(prior.route()))["impact"]
    legacy.pop("horizon", None)
    assert ImpactPlan.read(legacy, prior.identity).horizon == 0
    with pytest.raises(ValueError):
        replace(prior, horizon=8)
    rows = tuple(sample(i) for i in range(300))
    plan = replace(
        prior, rows=rows, questions=tuple(r.question for r in rows), horizon=8
    )
    record = json.loads(json.dumps(plan.route()))["impact"]
    assert ImpactPlan.read(record, prior.identity) == plan
    for bad in (True, 1, 17, -1, 3.5, None):
        with pytest.raises(ValueError):
            ImpactPlan.read(record | {"horizon": bad}, prior.identity)
