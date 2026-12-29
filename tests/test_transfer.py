import pytest
import torch

from steering.guard import Review
from steering.meaning import Fidelity
from steering.prefix import Prefix
from steering.ranking import Assessment
from steering.transfer import Alternative, Source, Transfer


def rating(
    name: str, hits: int, matched: int = 4, repeat: float = 0.0
) -> Review:
    return Review(
        name,
        tuple(
            Assessment(
                i < hits,
                Fidelity(
                    0.9, 0.12 if i < matched else -0.02, 0.0, repeat, False
                ),
            )
            for i in range(4)
        ),
    )


def test_selects_new_pair_only_for_a_clear_gain_without_losing_meaning() -> (
    None
):
    old = rating("base", 2)
    same = rating("same", 2)
    broken = rating("broken", 4, repeat=0.5)
    confused = rating("confused", 4, matched=3)
    better = rating("new", 3)
    assert Transfer.choose([old, same, broken, confused, better]) == better
    assert Transfer.choose([old, same, broken, confused]) == old


def test_rejects_mismatched_training_prompts() -> None:
    with pytest.raises(ValueError):
        Source.width({"en": ["one", "two"], "fa": ["one"]})
    with pytest.raises(ValueError):
        Source.width({"en": ["one", "one"]})
    assert Source.width({"en": ["a", "b"], "de": ["c", "d"]}) == 2


def test_pack_preserves_source_pair_and_groups_layers() -> None:
    jobs = [
        Alternative("en", t, str(i), Prefix(i, 1, torch.ones(2)))
        for t in ("fa", "ja", "de")
        for i in (10, 12)
    ]
    batches = list(Transfer.groups(jobs, 4, 8))
    assert len(batches) == 4 and sum(map(len, batches)) == 6
    assert all(len({c.prefix.layer for c in group}) == 1 for group in batches)
    assert [c.target for c in batches[0]] == ["fa", "ja"]
