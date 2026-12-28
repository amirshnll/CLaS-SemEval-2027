import torch

from steering.adaptive import Option
from steering.competition import Model
from steering.moments import Profiles
from steering.portfolio import Portfolio, Prompt
from steering.sharing import KnowledgeTransfer


def trials() -> tuple[Portfolio, Profiles]:
    codes = ("de", "en", "ja", "sw", "fa")
    states = torch.tensor(
        [[[1.0, 0.0]], [[0.0, 1.0]], [[0.0, -1.0]], [[0.01, 0.99]], [[0.1, 0.9]]]
    )
    profiles = Profiles(
        codes,
        states,
        states,
        torch.full_like(states, 0.5),
        states.unsqueeze(2),
        (90,) * 5,
    )
    opts = (Option("stream", 0, 2.0), Option("stream", 0, 3.0))
    noisy = torch.tensor([[0.35, 0.8, 0.42, 0.8], [0.8, 0.4, 0.79, 0.43]])
    evidence = {
        ("de", "en"): torch.tensor([[0.9] * 4, [0.96] * 4]),
        ("de", "ja"): torch.tensor([[0.3] * 4, [0.4] * 4]),
        ("de", "sw"): noisy,
        ("de", "fa"): torch.tensor([[0.70] * 4, [0.20] * 4]),
    }
    return Portfolio(
        Model.LLAMA, opts, evidence, {"de": torch.eye(4)}, frozenset()
    ), profiles


def test_transfer_uses_strong_same_source_donors_only_when_held_out_error_falls() -> (
    None
):
    base, profiles = trials()
    result = KnowledgeTransfer.fit(base, profiles)
    assert ("de", "sw") in result.links
    link = result.links["de", "sw"]
    assert link.donor == ("de", "en")
    assert 0 < link.weight <= 0.35
    assert link.after < link.before
    assert ("de", "fa") not in result.links
    assert ("de", "en") not in result.links
    assert torch.equal(result.portfolio.evidence["de", "en"], base.evidence["de", "en"])
    assert not torch.equal(
        result.portfolio.evidence["de", "sw"], base.evidence["de", "sw"]
    )
    assert base.evidence["de", "sw"][0, 0].item() < 0.36
    q = Prompt("de", "sw", "question")
    assert base.select([q], torch.eye(4)[:1]) != result.portfolio.select(
        [q], torch.eye(4)[:1]
    )


def test_donors_never_cross_sources() -> None:
    base, profiles = trials()
    base.evidence["fr", "en"] = base.evidence.pop(("de", "en"))
    assert not KnowledgeTransfer.fit(base, profiles).links
