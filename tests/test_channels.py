import pytest
import torch

from steering.channels import Atlas
from steering.moments import Profiles
from tests.models import TestModels


def profile() -> Profiles:
    rates = torch.full((3, 2, 32), 0.25)
    rates[0, 0, 2] = 0.96
    rates[1, 0, 4] = 0.95
    rates[2, 1, 1] = 0.9
    rates[:, 0, 5] = 1.0
    residual = torch.zeros(3, 2, 16)
    return Profiles(
        ("de", "fr", "sw"),
        residual,
        rates,
        rates,
        residual.unsqueeze(2),
        (1200, 900, 1000),
    )


def test_exclude_shared_neurons_from_language_evidence() -> None:
    atlas = Atlas.rank(profile(), 1)
    assert [
        (row.layer, row.index)
        for rows in atlas.channels.values()
        for row in rows
    ] == [(0, 2), (0, 4), (1, 1)]
    assert all(r.score > 0 for rows in atlas.channels.values() for r in rows)
    with pytest.raises(ValueError):
        Atlas.rank(profile(), 2)


@pytest.mark.parametrize("architecture", ["llama", "cohere2"])
def test_ablation_only_masks_selected_neurons_and_releases_hooks_on_failure(
    architecture: str,
) -> None:
    decoder = TestModels.decoder(architecture, 64)
    atlas = Atlas.rank(profile(), 1)
    neuron = decoder.layer(0).block.get_submodule("mlp.act_fn")
    x = torch.ones((2, 4, 32))
    original = neuron(x)
    with pytest.raises(RuntimeError), atlas.ablate(decoder, "de"):
        modified = neuron(x)
        assert not modified[:, :, 2].any()
        assert (modified != original).sum() == 8
        raise RuntimeError("stop")
    assert torch.equal(neuron(x), original)
    assert not neuron._forward_hooks
    controls = atlas.controls("de", 32)
    assert (
        len(controls) == 1
        and controls[0].layer == 0
        and controls[0].index != 2
    )
