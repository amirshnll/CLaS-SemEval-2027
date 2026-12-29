from dataclasses import replace

import pytest

from steering.impact_review import Grade, ImpactReview, PairResult


def test_abstentions_never_count_as_an_improvement() -> None:
    rows = [
        PairResult("a", True, False, "jibu", "jibu"),
        PairResult("b", True, True, "sawa", "sawa"),
    ]
    report = ImpactReview.compare(rows)
    assert (report.eligible, report.applied, report.changed) == (2, 1, 0)
    assert not report.preserved
    assert report.relevance.valid == 0


def test_identical_totals_cannot_hide_a_drop_on_a_different_question() -> None:
    a = PairResult(
        "a", True, True, "before", "after", Grade(2, 1), Grade(1, 2)
    )
    b = PairResult("b", True, True, "old", "new", Grade(0, 2), Grade(1, 1))
    report = ImpactReview.compare([a, b])
    assert report.relevance.gains == report.relevance.losses == 1
    assert report.fluency.gains == report.fluency.losses == 1
    assert not report.preserved
    assert ImpactReview.compare([replace(a, after=Grade(2, 2))]).preserved


def test_missing_judgments_do_not_turn_into_zero_or_equal_grades() -> None:
    row = PairResult("a", True, True, "x", "y", Grade(2, None), Grade(2, 1))
    report = ImpactReview.compare([row])
    assert report.relevance.valid == 1
    assert report.fluency.valid == 0
    assert report.fluency.losses == report.fluency.gains == 0
    assert not report.preserved


def test_decision_audit_rejects_misaligned_controls_and_invalid_ratings() -> (
    None
):
    row = PairResult("a", True, True, "x", "y", Grade(1, 0), Grade(2, 1))
    for group in (
        [],
        [row, row],
        [replace(row, eligible=False)],
        [replace(row, applied=False)],
    ):
        with pytest.raises(ValueError):
            ImpactReview.compare(group)
    with pytest.raises(ValueError):
        Grade(3, 0)
