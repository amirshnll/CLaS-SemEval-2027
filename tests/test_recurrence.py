import pytest
import torch
from torch import nn

from steering.recurrence import Recurrence


def observe(history: Recurrence, ids: list[int]) -> list[int]:
    return [
        int(history.observe(torch.tensor([token])).item()) for token in ids
    ]


def test_short_cycles_and_longer_recurring_spans_have_the_correct_lag() -> (
    None
):
    history = Recurrence(1, torch.device("cpu"), {99}, span=4, horizon=8)
    assert observe(history, [1, 2, 1, 2, 1, 2]) == [0, 0, 0, 0, 0, 2]
    assert observe(history, [3, 4, 5, 6, 7, 3, 4, 5, 6])[-1] == 5
    assert observe(history, [8, 8, 8, 8, 8])[-1] == 1


def test_recurrence_is_bounded_and_stops_at_the_first_end_marker_per_row() -> (
    None
):
    history = Recurrence(2, torch.device("cpu"), {0, 99}, span=3, horizon=4)
    for i in [1, 2, 3, 4, 5, 1, 2, 3]:
        assert history.observe(torch.tensor([i, i])).tolist() == [0, 0]
    for i in range(6):
        result = history.observe(torch.tensor([99 if i == 0 else 8, 8]))
    assert result.tolist() == [0, 1]
    assert not history.active[0]
    with pytest.raises(ValueError):
        history.observe(torch.tensor([1]))


def test_prompt_tokens_are_never_counted_and_failed_hooks_leave_no_state() -> (
    None
):
    layer = nn.Embedding(64, 8)
    history = Recurrence(1, torch.device("cpu"), {0}, span=4, horizon=8)
    with pytest.raises(ValueError), history.track(layer):
        layer(torch.tensor([[1, 2, 3, 4, 1, 2, 3, 4]]))
        assert history.step == 0
        for t in (1, 2, 3, 4):
            layer(torch.tensor([[t]]))
            assert history.lag.item() == 0
        layer(torch.tensor([[5, 6]]))
    assert not layer._forward_pre_hooks
    with history.track(layer):
        layer(torch.tensor([[1]]))
        assert history.step == 0
        for t in (2, 3, 4, 1, 2, 3, 4):
            layer(torch.tensor([[t]]))
        assert history.lag.item() == 0
    assert not layer._forward_pre_hooks


def test_only_the_generated_prefix_affects_the_detector() -> None:
    history = Recurrence(2, torch.device("cpu"), {0}, span=4, horizon=12)
    for i in range(1, 17):
        lag = history.observe(torch.tensor([i % 4 + 1, i]))
        assert lag.tolist() == [0 if i < 8 else 4, 0]
    assert history.step == 16
    with pytest.raises(ValueError):
        Recurrence(1, torch.device("cpu"), {0}, span=0)
