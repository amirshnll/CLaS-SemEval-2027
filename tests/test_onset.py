import pytest
import torch

from steering.guard import Review
from steering.meaning import Fidelity
from steering.onset import Dose, Search
from steering.ranking import Assessment
from steering.transition import Transition


def sample(name: str, count: int, rep: float = 0.0) -> Review:
    return Review(
        name,
        tuple(
            Assessment(i < count, Fidelity(0.9, 0.12, 0.0, rep, False))
            for i in range(10)
        ),
    )


def test_prefers_faithful_nonrepeating_output_to_target_language_loops() -> (
    None
):
    weak, strong = Dose(10, 1.5, 1.0), Dose(10, 3.0, 1.0)
    trials = {strong: sample("strong", 10, 0.65), weak: sample("weak", 9)}
    assert Search.best(trials, trials) == weak
    assert Search.best(trials, {strong: sample("strong", 10)}) == strong
    with pytest.raises(ValueError):
        Search.best(trials, {})


def test_holds_out_distinct_strengths_for_confirmation() -> None:
    doses = Search.grid(10)
    assert len(set(doses)) == len(doses)
    choices = {d: sample(str(i), 9) for i, d in enumerate(doses)}
    selected = Search.shortlist(choices, 4)
    assert len(selected) == 4 and selected[0].cost == min(
        d.cost for d in doses
    )
    with pytest.raises(ValueError):
        Dose(10, -1.0, 1.0)


def test_transition_only_applies_once() -> None:
    transition = Transition(10, torch.ones(5, 3))
    prefix = Dose(10, 2.0, 0.5).apply(transition)
    assert prefix.steps == 1 and prefix.lead is not None
    assert torch.equal(prefix.vector, torch.ones(3))
    with pytest.raises(ValueError):
        Dose(11, 2.0, 0.5).apply(transition)
