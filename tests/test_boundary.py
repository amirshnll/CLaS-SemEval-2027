import pytest
import torch

from steering.pooling import ResidualPool
from steering.ranking import Setting
from steering.selection import Directions, Grid


def test_last_token_pooling_keeps_attention_on_the_question() -> None:
    mask = torch.tensor([[0, 1, 1], [1, 1, 1]])
    pool = ResidualPool.last(mask)
    assert pool.weights[:, 0].tolist() == [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]
    assert mask.sum().item() == 5
    with pytest.raises(ValueError):
        ResidualPool.last(torch.tensor([[1, 0]]))


def test_grid_includes_boundary_and_blended_directions_per_layer() -> None:
    settings = Grid((10, 20), (16, 64), boundary=True).settings()
    assert {s.mix for s in settings} == {0.0, 0.5, 1.0}
    assert [s.layer for s in settings] == sorted(s.layer for s in settings)
    assert len(settings) == len(set(settings))
    with pytest.raises(ValueError):
        Setting(5, 16, 2.0, 4, mix=1.1)


def test_combines_answer_start_and_content_contrasts() -> None:
    zero = torch.zeros(4, 2)
    a = torch.tensor([[1.0, 0.0]]).repeat(4, 1)
    b = torch.tensor([[0.0, 2.0]]).repeat(4, 1)
    bank = Directions({5: zero}, {5: a}, {}, {5: b})
    assert bank.prefix(Setting(5, 4, 2.0, 3, mix=1.0)).vector.tolist() == [
        0.0,
        4.0,
    ]
    assert bank.prefix(Setting(5, 4, 2.0, 3, mix=0.5)).vector.tolist() == [
        1.0,
        2.0,
    ]
    with pytest.raises(ValueError):
        Directions({5: zero}, {5: a}, {}).prefix(
            Setting(5, 4, 2.0, 3, mix=1.0)
        )
