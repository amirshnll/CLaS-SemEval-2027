import pytest
import torch

from steering.adaptive import Option
from steering.guard import Review
from steering.meaning import Fidelity
from steering.ranking import Assessment
from steering.routing import Challenger, Selection


def rating(
    name: str, hits: int, matched: int = 4, repeat: float = 0.0
) -> Review:
    return Review(
        name,
        tuple(
            Assessment(
                i < hits,
                Fidelity(
                    0.95, 0.1 if i < matched else -0.1, 0.0, repeat, False
                ),
            )
            for i in range(4)
        ),
    )


def test_refuses_a_gain_at_the_expense_of_meaning_or_repetition() -> None:
    base = rating("base", 2)
    assert (
        Selection.choose(
            [base, rating("more", 4, 3), rating("loop", 4, 4, 0.2)]
        )
        == base
    )
    assert Selection.choose([base, rating("better", 3)]).name == "better"
    assert Selection.choose([base, rating("same", 2)]) == base
    with pytest.raises(ValueError):
        Selection.choose([])
    with pytest.raises(ValueError):
        Selection.choose([base, base])


def test_guard_keeps_the_original_and_two_distinct_contenders() -> None:
    options = [
        Option("base", 5, 1.0),
        Option("scaled", 5, 1.0),
        Option("stream", 10, 2.5),
        Option("boundary", 6, 2.0),
    ]
    initial = {o: rating(o.name, i + 1) for i, o in enumerate(options)}
    assert Selection.shortlist(initial) == [options[0], options[3], options[2]]
    with pytest.raises(ValueError):
        Selection.shortlist({options[2]: initial[options[2]]})


def test_mixed_batches_keep_interventions_and_layers_separate() -> None:
    options = [
        Option("base", 5, 1.0),
        Option("scaled", 5, 1.0),
        Option("stream", 5, 2.0),
        Option("boundary", 6, 2.0),
    ]
    items = [
        Challenger("en", t, o, torch.ones(4))
        for t in ("fa", "ja", "de")
        for o in options
    ]
    groups = list(Challenger.batches(items, 8))
    assert sum(map(len, groups)) == len(items)
    for group in groups:
        assert len({c.group for c in group}) == 1
        assert sum(len(c.factors) for c in group) <= 8
    with pytest.raises(ValueError):
        list(Challenger.batches(items, 3))
