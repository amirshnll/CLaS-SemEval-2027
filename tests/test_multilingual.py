import pytest
import torch

from steering.meaning import Fidelity
from steering.multilingual import Candidate, Centers, Sweep
from steering.ranking import Setting


def test_rebases_each_target_to_the_actual_source() -> None:
    raw = {
        code: {1: torch.full((4, 2), x)}
        for code, x in [("en", 1.0), ("de", 2.0), ("fa", 5.0)]
    }
    bank = Centers(raw, raw, {})
    setting = Setting(1, 4, 0.5, 4)
    assert bank.direction("de", "fa").prefix(setting).vector.tolist() == [
        1.5,
        1.5,
    ]
    assert bank.direction("en", "fa").prefix(setting).vector.tolist() == [
        2.0,
        2.0,
    ]
    with pytest.raises(ValueError):
        bank.direction("de", "de")


def test_scores_interleaved_languages_without_label_leakage() -> None:
    setting = Setting(5, 16, 1.5, 4)
    choices = [Candidate("ja", setting), Candidate("fa", setting)]
    fidelity = Fidelity(0.9, 0.1, 0.0, 0.0, False)
    grouped = Sweep.split(choices, ["ja", "fa", "en", "fa"], [fidelity] * 4)
    assert grouped["ja"][0].rate == 0.5
    assert grouped["fa"][0].rate == 1.0
    with pytest.raises(ValueError):
        Sweep.split(choices, ["ja"], [fidelity])


def test_candidate_batches_fit_and_do_not_mix_layers() -> None:
    jobs = [
        Candidate(code, Setting(i, 32, 1.0, 4))
        for code in ("fa", "ja", "fr")
        for i in (10, 12)
    ]
    groups = list(Sweep.batches(jobs, 4, 8))
    assert len(groups) == 4
    assert all(
        len(group) <= 2 and len({c.setting.layer for c in group}) == 1
        for group in groups
    )
    assert {c for group in groups for c in group} == set(jobs)
