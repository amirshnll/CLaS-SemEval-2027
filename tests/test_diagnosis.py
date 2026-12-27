import pytest
import torch

from steering.diagnosis import Components, ErrorProfile
from steering.prefix import Prefix
from steering.quality import Ballot


def test_selects_distinct_failures_and_a_clean_control() -> None:
    ballots = [
        Ballot(True, 0, 1),
        Ballot(True, 1, 1),
        Ballot(False, 2, 2),
        Ballot(True, 2, 2),
        Ballot(True, None, 2),
        Ballot(True, 2, 2),
    ]
    outputs = [
        "not relevant",
        "example " * 50,
        "wrong language",
        "clear",
        "unscored",
        "fine",
    ]
    errors = ErrorProfile.measure(ballots, outputs)
    assert errors.unrelated == 2
    assert errors.incorrect_language == 1
    assert errors.heavy == 1
    assert errors.unrated == 1
    assert errors.indices == [0, 1, 2, 3]
    assert len(set(errors.indices)) == len(errors.indices)
    with pytest.raises(ValueError):
        ErrorProfile.measure(ballots, outputs[:2])


def test_a_failed_vote_is_not_a_relevance_error() -> None:
    result = ErrorProfile.measure([Ballot(True, None, None)], ["hello"])
    assert result.unrated == 1
    assert result.unrelated == result.incorrect_language == result.heavy == 0
    assert result.indices == [0]


def test_ablation_isolates_context_and_last_position_without_mutating_the_plan() -> (
    None
):
    control = Prefix(2, 5, torch.ones(8), 0.4, torch.ones(3, 8))
    versions = Components(control)
    last = versions.last()
    assert last.steps == 1 and last.lead is None and last.context == 0
    assert torch.equal(last.vector, control.vector)
    assert control.steps == 5 and control.lead is not None
    assert versions.layer == 2
