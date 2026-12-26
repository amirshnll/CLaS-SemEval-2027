import pytest

from steering.competition import Track
from steering.coverage import Coverage


def test_prepares_every_unique_pair_once() -> None:
    coverage = Coverage("ja")
    expected = set(
        Track("t1").pairs() + Track("t2").pairs() + Track("t3", "ja").pairs()
    )
    assert len(coverage.pairs) == len(expected) == 200
    assert set(coverage.pairs) == expected
    assert coverage.sources["en"] == "de"
    assert len(coverage.sources) == 20
    assert all(t != s for t, s in coverage.sources.items())
    assert coverage.pairs == Coverage("ja").pairs
    with pytest.raises(ValueError):
        _ = Coverage("fa").pairs


def test_grid_contains_multiple_interventions_per_language() -> None:
    jobs = Coverage.candidates(["fa", "ja"], [12, 18])
    assert len(jobs) == len(set(jobs))
    assert {j.target for j in jobs} == {"fa", "ja"}
    assert {j.setting.layer for j in jobs} == {12, 18}
    assert {j.setting.mix for j in jobs} == {0.0, 0.5, 1.0}
