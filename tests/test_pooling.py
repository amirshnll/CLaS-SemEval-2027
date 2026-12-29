import pytest
import torch
from torch import nn

from steering.pooling import ResidualPool


class TestPool:
    def test_each_sentence_has_equal_weight_without_padding(self) -> None:
        block = nn.Identity()
        mask = torch.tensor([[0, 1], [1, 1]])
        values = torch.tensor(
            [[[9.0, 9.0], [3.0, 5.0]], [[4.0, 1.0], [2.0, 3.0]]]
        )
        pool = ResidualPool(mask)
        with pool.capture(block):
            block(values)
        assert pool.rows.tolist() == [[3.0, 5.0], [3.0, 2.0]]
        assert not block._forward_hooks

    def test_rejects_empty_sequences(self) -> None:
        with pytest.raises(ValueError):
            ResidualPool(torch.zeros(2, 1))

    def test_empty_capture_fails_explicitly(self) -> None:
        with pytest.raises(RuntimeError):
            _ = ResidualPool(torch.ones(1, 1)).rows
