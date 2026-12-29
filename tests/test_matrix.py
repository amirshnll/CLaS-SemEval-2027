import pytest
import torch
from torch import nn

from steering.coverage import Coverage
from steering.decoder import Tokens
from steering.matrix import Item, Matrix
from steering.prefix import Prefix, PulseBatch


def test_per_example_interventions_do_not_mix_sources() -> None:
    block = nn.Identity()
    batch = Tokens(
        torch.ones(2, 3, dtype=torch.long),
        torch.ones(2, 3),
        torch.tensor([[True, False, False], [False, True, False]]),
    )
    choices = [
        Prefix(1, 1, torch.tensor([2.0]), 0.5),
        Prefix(1, 3, torch.tensor([4.0]), 0.75),
    ]
    paired = PulseBatch.paired(batch, choices)
    with paired.apply(block):
        assert block(torch.zeros(2, 3, 1)).squeeze(-1).tolist() == [
            [1.0, 0.0, 2.0],
            [0.0, 3.0, 4.0],
        ]
        assert block(torch.zeros(2, 1, 1)).flatten().tolist() == [0.0, 4.0]
    with pytest.raises(ValueError):
        PulseBatch.paired(batch, choices[:1])


def test_matrix_schedules_each_requested_pair_and_index_once() -> None:
    scheduled = Matrix.schedule(Coverage("ja"), [1, 8, 19])
    assert len(set(scheduled)) == 600
    assert Item("de", "en", 8) in scheduled
    assert Item("fa", "ja", 19) in scheduled
    with pytest.raises(ValueError):
        Matrix.schedule(Coverage("ja"), [0, 0])


def test_preserves_question_ids_when_sorting_into_batches() -> None:
    keys = [Item("en", code, 0) for code in ("fa", "ja", "fr")]
    settings = {
        (k.source, k.target): Prefix(
            2 if k.target == "ja" else 1, 3, torch.ones(4)
        )
        for k in keys
    }
    groups = list(Matrix.batches(keys, settings, 2))
    assert groups == [[keys[0], keys[2]], [keys[1]]]
