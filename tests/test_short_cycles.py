import pytest
import torch

from steering.recurrence import Recurrence
from tests.test_recurrence import observe


@pytest.mark.parametrize("period", [1, 2, 3, 4])
def test_short_cycles_require_three_full_copies_and_six_tokens(period: int) -> None:
    history = Recurrence(1, torch.device("cpu"), {0}, early=True)
    pattern = list(range(1, period + 1))
    count = max(6, 3 * period)
    matches = observe(history, [7, 8, 9] + pattern * (count // period))
    assert matches[:-1] == [0] * (len(matches) - 1)
    assert matches[-1] == period
    assert history.last.item() == count + 3
    assert observe(history, [8, 9, 10]) == [0, 0, 0]
    assert history.last.item() == count + 3
    history.reset()
    assert history.events() == [[]]
    assert observe(history, [7] * 6) == [0, 0, 0, 0, 0, 1]


def test_short_cycle_detection_is_opt_in_and_respects_end_tokens_and_long_repeats() -> (
    None
):
    default = Recurrence(1, torch.device("cpu"), {0})
    assert observe(default, [3] * 12) == [0] * 12
    early = Recurrence(2, torch.device("cpu"), {0}, early=True)
    for i in range(6):
        result = early.observe(torch.tensor([0 if i == 3 else 3, 3]))
    assert result.tolist() == [0, 1]
    assert early.events() == [[], [6]]
    history = Recurrence(1, torch.device("cpu"), {0}, early=True)
    sequence = list(range(1, 14))
    assert observe(history, sequence + sequence[:-1]) == [0] * 24 + [13]
    with pytest.raises(ValueError):
        Recurrence(1, torch.device("cpu"), {0}, horizon=2, early=True)
