from contextlib import nullcontext
from unittest.mock import Mock

import pytest
import torch

from steering.counterfactual import Forecast, Trajectory
from steering.recurrence import Recurrence
from steering.window import AdaptiveProbe, Window


def test_window_grows_with_cycle_length_and_sparse_evidence() -> None:
    assert [Window.width(p, 32, 100) for p in (4, 13, 22, 65)] == [
        8,
        16,
        24,
        32,
    ]
    assert Window.width(5, 16, 80) > Window.width(5, 32, 80)
    assert Window.width(5, 32, 80, semantic=True) >= 24
    assert Window.width(128, 28, 13) == 13
    assert Window.width(14, 32, 7) == 0
    with pytest.raises(ValueError):
        Window.width(-1, 30, 120)


def test_mixed_horizons_keep_order_and_skip_inactive_rows() -> None:
    h = Recurrence(5, torch.device("cpu"), set())
    h.step = 65
    h.lag = torch.tensor([28, 3, 7, 12, 1])
    h.matches = [h.lag] * 65
    first = torch.tensor([True, True, False, True, True])
    mask = torch.ones(5, 3, dtype=torch.bool)
    probe = AdaptiveProbe(mask, Mock())
    preview = Mock()
    preview.capture.return_value = nullcontext()

    def predict(
        history: Recurrence,
        chosen: torch.Tensor,
        before: torch.Tensor,
        after: torch.Tensor,
        width: int,
        resume: object,
    ) -> list[Forecast]:
        return [
            Forecast(
                Trajectory((i,) * width, 1, False),
                Trajectory((i + 1,) * width, int(i == 1), False),
            )
            for i in chosen.nonzero().flatten().tolist()
        ]

    preview.predict.side_effect = predict
    x = torch.randn(5, 12)
    with probe.compare(preview, Mock(), 1024):
        assert probe.improves(h, first, x, -x).tolist() == [
            True,
            False,
            True,
            True,
        ]
    assert preview.predict.call_count == 3
    assert {i: len(f.control.tokens) for i, f in probe.forecasts.items()} == {
        0: 32,
        1: 8,
        3: 16,
        4: 8,
    }
    with probe.compare(preview, Mock(), 70):
        assert not probe.improves(h, first, x, -x).any()
    assert preview.predict.call_count == 3
