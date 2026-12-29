from pathlib import Path

import pytest
import torch

from steering.competition import Model
from steering.decoder import Precision
from steering.moments import Moments, Profiles


def test_collects_token_weighted_moments_without_including_padding() -> None:
    stats = Moments()
    stats.add(
        torch.tensor(
            [[[100.0, 200.0], [1.0, 2.0]], [[3.0, -4.0], [5.0, 8.0]]]
        ),
        torch.tensor([[0, 1], [1, 1]]),
    )
    stats.add(torch.tensor([[[7.0, 0.0]]]), torch.tensor([[1]]))
    assert stats.tokens == 4
    assert torch.allclose(stats.mean, torch.tensor([4.0, 1.5]))
    assert torch.allclose(stats.rate, torch.tensor([1.0, 0.5]))
    with pytest.raises(ValueError):
        stats.add(torch.zeros(1, 2, 2), torch.ones(1, 3))
    with pytest.raises(ValueError):
        _ = Moments().mean


def test_profiles_bind_activations_to_the_correct_model_and_language(
    tmp_path: Path,
) -> None:
    layers = torch.arange(16, dtype=torch.float).view(2, 2, 4)
    suffix = torch.ones(2, 2, 3, 4)
    profile = Profiles(
        ("en", "ja"),
        layers,
        layers + 1,
        torch.full_like(layers, 0.5),
        suffix,
        (31, 42),
    )
    path = tmp_path / "stats.safetensors"
    profile.save(path, Model.AYA, Precision.FP16)
    read = Profiles.load(path, Model.AYA, Precision.FP16, torch.device("cpu"))
    assert read.counts == (31, 42)
    assert torch.equal(read.residual, layers)
    assert torch.equal(read.boundary, suffix)
    assert read.index("ja") == 1
    with pytest.raises(ValueError):
        read.index("fr")
    with pytest.raises(ValueError):
        Profiles.load(path, Model.LLAMA, Precision.FP16, torch.device("cpu"))
    with pytest.raises(ValueError):
        Profiles.load(path, Model.AYA, Precision.BF16, torch.device("cpu"))
    with pytest.raises(ValueError):
        Profiles(("en", "en"), layers, layers, layers, suffix, (1, 1))
