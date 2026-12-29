from pathlib import Path

import pytest
import torch
from torch import nn

from steering.competition import Model
from steering.decoder import Tokens
from steering.prefix import Prefix, PulseBatch
from steering.store import PlanStore
from steering.transition import Transition


def test_identifies_fixed_chat_suffix_without_using_question_text() -> None:
    ids = torch.tensor([[0, 1, 7, 9, 3], [2, 4, 7, 9, 3]])
    content = torch.tensor(
        [[False, True, True, False, False], [True, True, False, False, False]]
    )
    batch = Tokens(ids, ids.ne(0), content)
    assert Transition.width(batch) == 2
    with pytest.raises(ValueError):
        Transition.width(Tokens(ids, ids.ne(0), torch.ones_like(content)))


def test_moves_only_the_initial_template_states_and_then_releases_control(
    tmp_path: Path,
) -> None:
    tokens = Tokens(
        torch.ones(1, 4, dtype=torch.long),
        torch.ones(1, 4),
        torch.tensor([[True, False, False, False]]),
    )
    layer = nn.Identity()
    shift = Transition(3, torch.tensor([[1.0], [2.0], [3.0]]))
    prefix = shift.prefix(2.0, 0.5)
    with prefix.apply(layer, tokens):
        assert layer(torch.zeros(1, 4, 1)).flatten().tolist() == [
            0.0,
            2.0,
            4.0,
            3.0,
        ]
        assert not layer(torch.zeros(1, 1, 1)).any()
    with pytest.raises(ValueError):
        PulseBatch.paired(
            Tokens(tokens.ids, tokens.mask, torch.ones_like(tokens.mask)),
            [prefix],
        )
    store = PlanStore(tmp_path)
    key = Model.LLAMA.identity("en", "ja", "fp16")
    store.save_prefix(key, prefix)
    saved = store.resolve(key, torch.device("cpu"))
    assert isinstance(saved, Prefix)
    assert saved.lead is not None
    assert saved.lead.flatten().tolist() == [2.0, 4.0]


def test_batching_does_not_change_the_control() -> None:
    p = Transition(1, torch.tensor([[2.0], [3.0]])).prefix(1.0, 1.0)
    tokens = Tokens(
        torch.ones(1, 3, dtype=torch.long),
        torch.ones(1, 3),
        torch.tensor([[True, False, False]]),
    )
    batch = PulseBatch.expand(tokens, [p, Prefix(1, 1, torch.zeros(1))])
    block = nn.Identity()
    with batch.apply(block):
        assert block(torch.zeros(2, 3, 1)).squeeze(-1).tolist() == [
            [0.0, 2.0, 3.0],
            [0.0, 0.0, 0.0],
        ]
