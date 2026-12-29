import json
from pathlib import Path

import pytest

from evaluate import harmonic
from steering.competition import Model
from steering.quality import Ballot, Quality
from steering.suite import Ledger, Suite, Summary


def test_suite_keeps_each_pair_once_across_overlapping_tracks() -> None:
    assert len(Suite("t3", "ja").pairs()) == 19
    assert len(Suite("all", "ja").pairs()) == 200
    assert len(set(Suite("all", "de").pairs())) == 200
    assert ("fa", "ja") in Suite("t3", "ja").pairs()
    assert ("ja", "ja") not in Suite("all", "ja").pairs()
    with pytest.raises(ValueError):
        Suite("t3", "fa").pairs()


def test_macro_score_matches_official_component_aggregation() -> None:
    first = Quality.measure([Ballot(True, 0, 2), Ballot(True, 1, 2)])
    second = Quality.measure([Ballot(False, 2, None), Ballot(True, 2, 1)])
    combined = Summary.aggregate([first, second])
    assert combined.overall == pytest.approx(harmonic(0.75, 0.625, 0.75))
    assert combined.overall != pytest.approx(
        (first.overall + second.overall) / 2
    )
    assert combined.missing == (0, 1)
    with pytest.raises(ValueError):
        Summary.aggregate([])


def test_does_not_report_incomplete_or_extra_routes() -> None:
    suite = Suite("t3", "ja")
    quality = Quality.measure([Ballot(True, 2, 2)])
    rows = {pair: quality for pair in suite.pairs()}
    scores = Summary(suite, rows).report()
    assert scores["t3"].overall == 1
    del rows["en", "ja"]
    with pytest.raises(ValueError):
        Summary(suite, rows).report()
    rows["ja", "en"] = quality
    with pytest.raises(ValueError):
        Summary(suite, rows).report()


def test_resuming_a_review_requires_identical_inputs_and_judge(
    tmp_path: Path,
) -> None:
    path = tmp_path / "en_to_ja.json"
    path.write_text("first")
    ledger = Ledger(tmp_path / "ratings", Model.LLAMA, 28, 21200)
    p = ledger.directory(path)
    assert not p.exists()
    p.mkdir(parents=True)
    (p / "ratings.jsonl").write_text(json.dumps({"index": 1}))
    assert ledger.directory(path) == p
    assert (
        Ledger(tmp_path / "ratings", Model.AYA, 28, 21200).directory(path) != p
    )
    assert (
        Ledger(tmp_path / "ratings", Model.LLAMA, 24, 18500).directory(path)
        != p
    )
    path.write_text("second")
    assert ledger.directory(path) != p
