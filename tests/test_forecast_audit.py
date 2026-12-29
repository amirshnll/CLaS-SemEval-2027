from dataclasses import replace

import pytest
import torch

from steering.counterfactual import Forecast, Trajectory
from steering.forecast_audit import ForecastAudit, OppositeProbe
from steering.impact import Intervention


def decision() -> Intervention:
    return Intervention(
        2,
        (0.25,) * 10,
        True,
        Forecast(
            Trajectory((7, 7, 7), 3, False), Trajectory((6, 5, 4), 0, False)
        ),
    )


def test_replay_takes_only_the_opposite_action_on_the_same_rows() -> None:
    a = decision()
    b = replace(a, applied=False)
    probe = OppositeProbe(torch.ones(3, 1, dtype=torch.bool), [a, b, a])
    assert probe.choose(
        torch.tensor([False, True, True]), torch.ones(2, 10)
    ).tolist() == [True, False]


def test_compare_both_forecasts_from_decision_time() -> None:
    point = decision()
    replay = replace(point, applied=False, forecast=None)
    a = [1, 2, 6, 5, 4, 0]
    b = [1, 2, 7, 3, 7, 0]
    result = ForecastAudit.compare(point, replay, a, b)
    assert result is not None
    assert result.control.actual == (7, 3, 7)
    assert result.control.prefix == 1
    assert result.treatment.prefix == 3
    assert result.treatment.exact and not result.control.exact
    assert (
        ForecastAudit.compare(
            replace(point, applied=False), replace(replay, applied=True), b, a
        )
        == result
    )
    for wrong in [
        replace(replay, step=1),
        replace(replay, applied=True),
        replace(replay, features=(0.0,) * 10),
    ]:
        with pytest.raises(ValueError):
            ForecastAudit.compare(point, wrong, a, b)
    with pytest.raises(ValueError):
        ForecastAudit.compare(point, replay, a, [0, 2, 7, 7, 7])


def test_skip_rows_without_a_decision_and_stop_comparing_at_eos() -> None:
    idle = Intervention(0, (), False)
    assert ForecastAudit.compare(idle, idle, [1, 2, 3], [1, 2, 3]) is None
    with pytest.raises(ValueError):
        ForecastAudit.compare(idle, idle, [1, 2, 3], [1, 2, 4])
    point = decision()
    forecast = Forecast(
        Trajectory((7, 7, 7), 3, False), Trajectory((6, 99), 0, True)
    )
    result = ForecastAudit.compare(
        replace(point, forecast=forecast),
        replace(point, applied=False, forecast=None),
        [1, 2, 6, 99, 0, 0],
        [1, 2, 7, 7, 7, 8],
    )
    assert result is not None and result.treatment.exact
    assert result.treatment.actual == (6, 99)
