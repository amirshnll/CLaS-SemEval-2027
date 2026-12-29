import pytest
import torch
from torch import nn

from steering.baselines import DiffMean, Lape
from steering.competition import Model


def test_diffmean_moves_the_whole_residual_by_the_normalized_contrast() -> (
    None
):
    block = nn.Identity()
    states = torch.zeros(2, 3, 2)
    ref = DiffMean.for_model(Model.LLAMA)
    assert (ref.layer, ref.strength) == (20, 5.0)
    with ref.apply(block, torch.tensor([2.0, -4.0]), torch.tensor([5.0, 0.0])):
        changed = block(states)
        assert torch.allclose(
            changed, torch.tensor([3.0, 4.0]).expand_as(states)
        )
        assert torch.allclose(block(states[:, :1]), changed[:, :1])
    assert torch.equal(block(states), states)
    assert DiffMean.for_model(Model.AYA) == DiffMean(4, 10.0)


def test_lape_selects_low_entropy_frequent_neurons_across_layers() -> None:
    rates = torch.full((3, 2, 20), 0.05)
    rates[:, 1, 4] = 0.9
    rates[1, 0, 2] = 0.95
    rates[2, 1, 7] = 0.92
    selected = Lape.select(rates, 0.05)
    assert selected.shape == rates.shape
    assert selected.sum() == 2
    assert selected[1, 0, 2] and selected[2, 1, 7]
    assert not selected[:, 1, 4].any()
    assert not Lape.select(torch.zeros_like(rates), 0.05).any()
    for bad in (0.0, -1.0, 1.1):
        with pytest.raises(ValueError):
            Lape.select(rates, bad)


def test_lape_suppresses_source_before_adding_target_and_restores_hooks() -> (
    None
):
    block = nn.Identity()
    x = torch.tensor([[[7.0, 8.0, 9.0, 10.0]]])
    source = torch.tensor([True, False, True, False])
    boost = torch.tensor([0.0, 0.5, 2.0, 0.0])
    with Lape.gate(block, source, boost):
        assert block(x).tolist() == [[[0.0, 8.5, 2.0, 10.0]]]
        assert torch.equal(x, torch.tensor([[[7.0, 8.0, 9.0, 10.0]]]))
    assert torch.equal(block(x), x)
