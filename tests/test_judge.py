import json
from pathlib import Path

import pytest

from evaluate import JUDGE_USER, OR_SYSTEM
from steering.judge import Batch, Rating, Review


def test_reuses_reference_rubric_and_raw_question(tmp_path: Path) -> None:
    path = tmp_path / "en_to_fa.json"
    row = {
        "question_idx": 0,
        "original_prompt": "Who?",
        "input": "Who?",
        "output": "پاسخ",
    }
    data = {"source_language": "en", "target_language": "fa", "results": [row]}
    path.write_text(json.dumps(data))
    jobs = Review.read(path)
    assert [r.metric for r in jobs] == ["or", "lq"]
    assert jobs[0].messages == [
        {
            "role": "system",
            "content": OR_SYSTEM.format(source="English", target="Persian"),
        },
        {
            "role": "user",
            "content": JUDGE_USER.format(
                source="English", target="Persian", question="Who?", response="پاسخ"
            ),
        },
    ]
    row["input"] = "changed"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        Review.read(path)


def test_failed_ratings_are_explicit() -> None:
    assert Rating.read("Good. Rating: [[2]]").value == 2
    assert Rating.read("Rating: [[5]]").value is None


def test_batch_budget_controls_padding_without_truncation() -> None:
    groups = list(Batch.partition([9, 2, 7, 3, 9], 3, 18))
    assert groups == [[1, 3], [2, 0], [4]]
    with pytest.raises(ValueError):
        list(Batch.partition([19], 1, 18))
