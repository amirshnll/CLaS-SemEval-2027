import pytest
import torch

from steering.prefix import Prefix
from steering.ranking import Setting
from steering.stability import Stability


def test_recover_pooled_scale_from_the_saved_vector() -> None:
    unit = torch.tensor([1.0, 0.0, -1.0])
    prefix = Prefix(12, 4, unit * 1.25, 0.5)
    assert Stability.infer(prefix, unit, 64) == Setting(12, 64, 1.25, 4, 0.5)
    with pytest.raises(ValueError):
        Stability.infer(prefix, torch.ones(3), 64)


def test_trials_resample_questions_together_for_every_window() -> None:
    result = Stability.compare(
        [False, False, True, True],
        [[True] * 4, [True, False, True, True], [True] * 4],
    )
    assert result.rates == [1.0, 0.75, 1.0]
    assert result.worst_gain == 0.25
    assert result.change.delta == pytest.approx(5 / 12)
    assert result.spread == 0.25
    with pytest.raises(ValueError):
        Stability.compare([False, False], [[True, False]])
    with pytest.raises(ValueError):
        Stability.compare(
            [False, False], [[True, False], [True], [True, True]]
        )


def test_rejects_repeated_training_examples_between_windows() -> None:
    assert Stability.windows(64, [0, 64, 128]) == [0, 64, 128]
    with pytest.raises(ValueError):
        Stability.windows(64, [0, 32, 128])
