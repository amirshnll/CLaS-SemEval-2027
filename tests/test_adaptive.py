import pytest
import torch
from torch import nn

from steering.adaptive import Adjustment, Correction, Option
from steering.decoder import Tokens
from steering.prefix import Prefix, PulseBatch


def test_each_question_has_its_own_bounded_response_to_language_evidence() -> (
    None
):
    origin = torch.zeros(2, 3)
    target = origin.clone()
    target[:, 0] = 1
    current = torch.stack([origin, target, 2 * target, -5 * target])
    current[:, :, 2] = 3200
    gains = Adjustment(origin, target).scale(current)
    assert gains.shape == (4,)
    assert gains.tolist() == pytest.approx([1.0, 0.50, 0.50, 1.35])
    assert torch.equal(
        Adjustment(origin, origin).scale(current), torch.ones(4)
    )
    with pytest.raises(ValueError):
        Adjustment(origin, target).scale(current[:, :1])


def test_gain_scales_template_and_initial_step_per_row() -> None:
    tokens = Tokens(
        torch.ones(2, 4, dtype=torch.long),
        torch.ones(2, 4, dtype=torch.long),
        torch.tensor([[True, False, False, False]] * 2),
    )
    prefix = Prefix(2, 1, torch.ones(3), lead=torch.full((1, 3), 2.0))
    original = PulseBatch.paired(tokens, [prefix, prefix])
    scaled = Correction.modulate(original, torch.tensor([0.5, 1.25]))
    block = nn.Identity()
    base = torch.zeros(2, 4, 3)
    with scaled.apply(block):
        values = block(base)
        assert not values[:, :2].any()
        assert values[:, -2, 0].tolist() == [1.0, 2.5]
        assert values[:, -1, 0].tolist() == [0.5, 1.25]
        assert torch.equal(block(base), base)
    assert torch.equal(block(base), base)
    assert torch.equal(original.vectors, torch.ones(2, 3))
    with pytest.raises(ValueError):
        Correction.modulate(original, torch.tensor([1.0]))


def test_stream_changes_all_positions_and_restores_the_original_block() -> (
    None
):
    block = nn.Identity()
    inputs = torch.zeros(2, 4, 3)
    with Correction.stream(
        block, torch.tensor([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
    ):
        result = block(inputs)
        assert result[0, :, 0].sum() == 4
        assert result[1, :, 1].sum() == 8
        assert block(inputs[:, :1])[0, 0, 0] == 1
    assert torch.equal(block(inputs), inputs)
    with pytest.raises(ValueError):
        Option("unsupported", 3, 1.0)
    with pytest.raises(ValueError):
        Option("stream", 0, float("inf"))
