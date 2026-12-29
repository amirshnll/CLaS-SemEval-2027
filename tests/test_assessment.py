import json
from pathlib import Path

import pytest

from steering.assessment import ExperimentScore, Ratings
from steering.language import LanguageScore
from steering.quality import Ballot


def test_reorders_the_judges_by_question_and_keeps_failures(
    tmp_path: Path,
) -> None:
    path = tmp_path / "ratings.jsonl"
    rows = [
        {"index": 1, "metric": "lq", "value": None},
        {"index": 0, "metric": "or", "value": 2},
        {"index": 1, "metric": "or", "value": 1},
        {"index": 0, "metric": "lq", "value": 2},
    ]
    path.write_text("\n".join(map(json.dumps, rows)))
    score = LanguageScore("model", "adaptive", "en", "ja", ("ja", "en"))
    assert Ratings.read(path, score) == [
        Ballot(True, 2, 2),
        Ballot(False, 1, None),
    ]
    path.write_text("\n".join(map(json.dumps, rows + [rows[0]])))
    with pytest.raises(ValueError):
        Ratings.read(path, score)
    path.write_text("\n".join(map(json.dumps, rows[1:])))
    with pytest.raises(ValueError):
        Ratings.read(path, score)


def test_refuses_a_comparison_across_models_or_languages() -> None:
    before = ExperimentScore("x", "en", "ja", [Ballot(True, 2, 2)] * 3)
    after = ExperimentScore("x", "en", "ja", [Ballot(False, 1, 1)] * 3)
    assert before.compare(after).language.losses == 3
    with pytest.raises(ValueError):
        before.compare(ExperimentScore("x", "en", "fa", after.ballots))
    with pytest.raises(ValueError):
        before.compare(ExperimentScore("y", "en", "ja", after.ballots))
