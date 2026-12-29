import json
from pathlib import Path

import torch

from steering.adaptive import Option
from steering.competition import Model
from steering.moments import Profiles
from steering.portfolio import Portfolio, Prompt
from steering.sharing import KnowledgeTransfer


def trials() -> tuple[Portfolio, Profiles]:
    codes = ("de", "en", "ja", "sw", "fa")
    states = torch.tensor(
        [
            [[1.0, 0.0]],
            [[0.0, 1.0]],
            [[0.0, -1.0]],
            [[0.01, 0.99]],
            [[0.1, 0.9]],
        ]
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


def test_strong_same_source_donors_must_reduce_held_out_error() -> None:
    base, profiles = trials()
    result = KnowledgeTransfer.fit(base, profiles)
    assert ("de", "sw") in result.links
    link = result.links["de", "sw"]
    assert link.donor == ("de", "en")
    assert 0 < link.weight <= 0.35
    assert link.after < link.before
    assert ("de", "fa") not in result.links
    assert ("de", "en") not in result.links
    assert torch.equal(
        result.portfolio.evidence["de", "en"], base.evidence["de", "en"]
    )
    assert not torch.equal(
        result.portfolio.evidence["de", "sw"], base.evidence["de", "sw"]
    )
    assert base.evidence["de", "sw"][0, 0].item() < 0.36
    q = Prompt("de", "sw", "question")
    assert base.select([q], torch.eye(4)[:1]) != result.portfolio.select(
        [q], torch.eye(4)[:1]
    )


def test_donor_cannot_change_a_choice_without_matched_confirmation(
    tmp_path: Path,
) -> None:
    base, profiles = trials()
    transfer = KnowledgeTransfer.fit(base, profiles)
    original = base.evidence["de", "sw"]
    competing = original.flip(0)
    transfer.portfolio.evidence["de", "sw"] = competing
    queries = [Prompt("de", "sw", "held out")]
    x = torch.eye(4)[:1]
    source = base.select(queries, x)[0]
    proposal = transfer.portfolio.select(queries, x)[0]
    assert proposal.option != source.option
    path = tmp_path / "routes.json"

    def accepted(
        before: float, after: float, *, complete: bool = True
    ) -> bool:
        rows = [
            {
                "name": o.name,
                "rows": [
                    {
                        "hit": True,
                        "fidelity": {
                            "similarity": score,
                            "margin": 0.1,
                            "missing_numbers": 0.0,
                            "repetition_rate": 0.1,
                            "empty": False,
                        },
                    }
                ]
                * 4,
            }
            for o, score in [(source.option, before), (proposal.option, after)]
        ]
        path.write_text(
            json.dumps(
                {
                    "model": base.model.value,
                    "revision": base.model.revision,
                    "routes": {
                        "de_to_sw": {"confirm": rows if complete else rows[:1]}
                    },
                }
            )
        )
        calibrated = transfer.confirmed(base, path)
        return calibrated.select(queries, x)[0].option == proposal.option

    assert not accepted(0.8, 0.3)
    assert not accepted(0.5, 0.8, complete=False)
    assert accepted(0.5, 0.8)


def test_donors_never_cross_sources() -> None:
    base, profiles = trials()
    base.evidence["fr", "en"] = base.evidence.pop(("de", "en"))
    assert not KnowledgeTransfer.fit(base, profiles).links
