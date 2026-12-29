from pathlib import Path

import pytest
import torch

from steering.adaptive import Option
from steering.artifacts import CalibratedRoutes, Directions
from steering.channels import Atlas, Channel
from steering.competition import Model
from steering.moments import Profiles
from steering.portfolio import Portfolio, Prompt
from steering.response_effect import Observation
from steering.sharing import Confirmation, VerifiedPortfolio


def test_direction_pack_recovers_all_active_coordinates(
    tmp_path: Path,
) -> None:
    p = Profiles(
        ("en", "sw"),
        torch.randn(2, 22, 4),
        torch.randn(2, 22, 31),
        torch.rand(2, 22, 31),
        torch.randn(2, 22, 5, 4),
        (30, 40),
    )
    atlas = Atlas({"en": (Channel(3, 4, 0.5),), "sw": (Channel(10, 8, 0.7),)})
    path = tmp_path / "directions.safetensors"
    Directions(p, atlas).save(path, Model.LLAMA, (16, 18, 20))
    d = Directions.load(path, Model.LLAMA, torch.device("cpu"))
    assert d.atlas == atlas
    assert torch.equal(d.profiles.residual, p.residual)
    assert torch.equal(
        d.profiles.residual[:, [16, 18, 20]], p.residual[:, [16, 18, 20]]
    )
    assert torch.equal(
        d.profiles.boundary[:, [16, 18, 20]], p.boundary[:, [16, 18, 20]]
    )
    assert d.profiles.gates[1, 10, 8] == p.gates[1, 10, 8]
    assert d.profiles.gates.count_nonzero() == 2
    with pytest.raises(ValueError):
        Directions.load(path, Model.AYA, torch.device("cpu"))


def test_route_pack_keeps_confirmation_and_overlap_guard(
    tmp_path: Path,
) -> None:
    path = tmp_path / "routes.safetensors"
    pair = ("en", "sw")
    opts = (Option("stream", 16, 1.0), Option("stream", 20, 2.0))
    base = Portfolio(
        Model.LLAMA,
        opts,
        {pair: torch.tensor([[0.7], [0.2]])},
        {"en": torch.zeros(1, 2)},
        frozenset({Observation.fingerprint("seen")}),
    )
    v = VerifiedPortfolio(
        base.model,
        opts,
        {pair: torch.tensor([[0.1], [0.9]])},
        base.examples,
        base.excluded,
        base,
        {
            pair: {
                opts[0].name: Confirmation(4, 2, 0.6, 0.2),
                opts[1].name: Confirmation(4, 4, 0.9, 0.05),
            }
        },
    )
    CalibratedRoutes.save(path, v)
    other = CalibratedRoutes.load(path, base.model, torch.device("cpu"))
    q = [Prompt("en", "sw", "new")]
    vec = torch.ones(1, 2)
    assert other.select(q, vec) == v.select(q, vec)
    assert other.select(q, vec)[0].option == opts[1]
    with pytest.raises(ValueError, match="overlap"):
        other.select([Prompt("en", "sw", "seen")], vec)
    with pytest.raises(ValueError):
        CalibratedRoutes.load(path, Model.AYA, torch.device("cpu"))
