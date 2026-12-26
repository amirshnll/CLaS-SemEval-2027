import pytest
import torch

from steering.features import Protection
from steering.ranking import Setting
from steering.selection import Development, Directions, Grid


def test_rejects_leakage_and_short_or_reused_questions() -> None:
    with pytest.raises(ValueError):
        Development(["a", "b"], ["c", " b "])
    with pytest.raises(ValueError):
        Development(["a"], ["b", "c"])
    with pytest.raises(ValueError):
        Development(["a", "a"], ["b", "c"])


def test_directions_keep_protected_semantics_and_use_the_configured_slice() -> None:
    source = torch.zeros(4, 3)
    target = torch.tensor(
        [[1.0, 2.0, 3.0], [1.0, 2.0, 3.0], [1.0, 6.0, 3.0], [1.0, 6.0, 3.0]]
    )
    protection = Protection(torch.tensor([[0.0, 0.0, 1.0]]))
    choices = Directions({5: source}, {5: target}, {5: protection})
    first = choices.prefix(Setting(5, 2, 2.0, 4, 0.5))
    full = choices.prefix(Setting(5, 4, 1.0, 6))
    assert torch.equal(first.vector, torch.tensor([2.0, 4.0, 0.0]))
    assert torch.equal(full.vector, torch.tensor([1.0, 4.0, 0.0]))
    assert first.context == 0.5 and full.steps == 6
    with pytest.raises(ValueError):
        choices.prefix(Setting(5, 5, 1.0, 4))


def test_batches_use_one_layer_and_respect_memory_limit() -> None:
    settings = Grid((10, 20), (16, 64)).settings()
    assert len(set(settings)) == len(settings)
    assert {s.layer for s in settings} == {10, 20}
    assert {s.samples for s in settings} == {16, 64}
    groups = list(Grid.batches(settings, 4, 24))
    assert all(
        len(group) <= 6 and len({s.layer for s in group}) == 1 for group in groups
    )
    assert [s for group in groups for s in group] == settings
    with pytest.raises(ValueError):
        list(Grid.batches(settings, 10, 8))
