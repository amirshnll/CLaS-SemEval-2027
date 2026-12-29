import pytest
import torch

from steering.phrase_guard import PhraseGuard
from steering.recurrence import Recurrence


def recorded(ids: list[int]) -> Recurrence:
    history = Recurrence(2, torch.device("cpu"), {99})
    for token in ids:
        history.observe(torch.tensor([token, token]))
    return history


def guard() -> PhraseGuard:
    words = torch.zeros(100, dtype=torch.bool)
    words[[21, 22]] = True
    return PhraseGuard(words, 5, 0.4)


def test_anticipates_repeated_words_without_reporting_a_completed_cycle() -> (
    None
):
    history = recorded([2, 3, 4, 5, 6, 21, 9, 2, 3, 4, 5, 6])
    history.active[1] = False
    assert guard().delays(history).tolist() == [7, 0]
    assert history.lag.tolist() == [0, 0]
    assert history.events() == [[], []]


def test_ignores_subwords_padding_and_incomplete_contexts() -> None:
    assert not guard().delays(recorded([3, 4, 5, 6, 21, 3, 4, 5, 6])).any()
    assert (
        not guard().delays(recorded([2, 3, 4, 5, 6, 7, 2, 3, 4, 5, 6])).any()
    )
    assert not guard().delays(recorded([21] * 4)).any()


def test_nearest_complete_match_survives_fork_without_disturbing_parent() -> (
    None
):
    history = recorded(
        [2, 3, 4, 5, 6, 21, 9, 2, 3, 4, 5, 6, 22, 2, 3, 4, 5, 6]
    )
    branch = history.fork(torch.tensor([1, 0, 1]))
    assert guard().delays(branch).tolist() == [6, 6, 6]
    branch.observe(torch.tensor([8, 8, 8]))
    assert not guard().delays(branch).any()
    assert guard().delays(history).tolist() == [6, 6]


def test_only_subtracts_shared_activity_with_a_bounded_fraction() -> None:
    past = torch.tensor([[2.0, 0.0], [1.0, 1.0], [0.0, 0.0]])
    current = torch.tensor([[1.0, 5.0], [-1.0, -1.0], [1.0, 4.0]])
    assert torch.allclose(
        guard().correction(past, current),
        torch.tensor([[0.4, 0.0], [0.0, 0.0], [0.0, 0.0]]),
    )


@pytest.mark.parametrize(
    "span,strength", [(1, 0.5), (13, 0.5), (5, -1.0), (5, 1.1)]
)
def test_invalid_phrase_control_is_rejected(
    span: int, strength: float
) -> None:
    with pytest.raises(ValueError):
        PhraseGuard(guard().words, span, strength)
    with pytest.raises(ValueError):
        PhraseGuard(torch.ones(8), 5, 0.4)
