import json
from pathlib import Path

import pytest

from steering.matched import Group, Matched
from steering.quality import Ballot


def test_language_sources_share_question_draws_in_the_paired_interval() -> None:
    yes = Ballot(True, 2, 2)
    no = Ballot(False, 2, 2)
    baseline = Group({"en_to_ja": [yes, no] * 5, "de_to_ja": [no, yes] * 5})
    candidate = Group({"en_to_ja": [no, yes] * 5, "de_to_ja": [yes, no] * 5})
    result = Matched(baseline, candidate).effect(300)
    assert result.lower == result.upper == result.delta == 0.0
    improved = Matched(
        Group({"en_to_ja": [no] * 10}), Group({"en_to_ja": [yes] * 10})
    ).effect(300)
    assert improved.lower == improved.upper == improved.delta == 1.0


def test_component_averages_and_missing_judge_scores_are_handled_per_route() -> None:
    rows = Group(
        {
            "ja": [Ballot(True, 1, None), Ballot(True, 2, 1)],
            "de": [Ballot(False, 2, 2), Ballot(True, 2, 2)],
        }
    )
    assert rows.quality.language == 0.75
    assert rows.quality.relevance == 0.875
    assert rows.quality.fluency == 0.75
    assert Matched(rows, rows).effect(300).upper == 0.0
    with pytest.raises(ValueError):
        Group({"ja": [Ballot(True, 1, 1)] * 2, "de": [Ballot(True, 1, 1)] * 4})
    with pytest.raises(ValueError):
        Matched(rows, Group({"en": [Ballot(True, 1, 2)] * 2})).effect(300)


def test_comparison_rejects_misaligned_questions_even_when_counts_match(
    tmp_path: Path,
) -> None:
    f = tmp_path / "test.json"
    f.write_text(
        json.dumps(
            {
                "results": [
                    {"question_idx": 0, "original_prompt": "a"},
                    {"question_idx": 1, "original_prompt": "b"},
                ]
            }
        )
    )
    g = tmp_path / "other.json"
    g.write_text(
        json.dumps(
            {
                "results": [
                    {"question_idx": 0, "original_prompt": "b"},
                    {"question_idx": 1, "original_prompt": "a"},
                ]
            }
        )
    )
    assert Group.questions(f) == ("a", "b")
    assert Group.questions(f) != Group.questions(g)
