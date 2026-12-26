import pytest

from steering.guard import Challenger, Review
from steering.meaning import Fidelity
from steering.ranking import Assessment


def evaluation(
    label: str, hits: int, margin: float = 0.1, repeat: float = 0.0
) -> Review:
    return Review(
        label,
        tuple(
            Assessment(i < hits, Fidelity(0.9, margin, 0.0, repeat, False))
            for i in range(10)
        ),
    )


def test_requires_language_improvement_without_losing_meaning() -> None:
    old = evaluation("before", 6)
    repeated = evaluation("stuck", 10, repeat=0.8)
    confused = evaluation("lost", 10, margin=-0.1)
    new = evaluation("after", 9)
    assert Challenger.choose([old, repeated, confused, new]) == new
    assert Challenger.choose([old, repeated, confused]) == old


def test_preserves_an_effective_incumbent_on_ties_or_regressions() -> None:
    old = evaluation("before", 10)
    assert Challenger.choose([old, evaluation("tie", 10)]) == old
    assert Challenger.choose([old, evaluation("after", 9)]) == old


def test_rejects_missing_or_inconsistent_candidates() -> None:
    first = evaluation("first", 4)
    with pytest.raises(ValueError):
        Challenger.choose([])
    with pytest.raises(ValueError):
        Challenger.choose([first, Review("second", first.rows[:-1])])
    with pytest.raises(ValueError):
        Challenger.choose([first, first])
