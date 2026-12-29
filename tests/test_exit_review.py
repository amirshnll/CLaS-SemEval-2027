from dataclasses import replace

import pytest

from steering.exit_review import ExitReview, Panel
from steering.guard import Review
from steering.meaning import Fidelity
from steering.ranking import Assessment


def panel(
    name: str, repetition: float, hit: bool = True, n: int = 28
) -> Panel:
    row = Assessment(hit, Fidelity(0.9, 0.07, 0.1, repetition, False))
    return Panel(tuple(str(i) for i in range(n)), Review(name, (row,) * n))


def test_keep_the_original_until_each_reference_is_beaten() -> None:
    old = panel("previous", 0.6)
    fixed = panel("fixed", 0.3)
    trial = panel("early", 0.4)
    decision = ExitReview().decide([old, fixed], [trial])
    assert decision.selected == "previous"
    assert not decision.comparisons[0].reasons
    assert "repetition" in decision.comparisons[1].reasons
    assert (
        ExitReview()
        .decide([old, fixed], [trial, panel("shield", 0.1)])
        .selected
        == "shield"
    )


@pytest.mark.parametrize(
    "reason",
    ["language", "similarity", "specificity", "numbers", "empty", "loops"],
)
def test_a_drop_in_quality_cannot_be_offset_by_less_repetition(
    reason: str,
) -> None:
    old = panel("old", 0.4)
    trial = panel("early", 0.1)
    first = trial.review.rows[0]
    f = first.fidelity
    changed = {
        "language": replace(first, hit=False),
        "similarity": Assessment(True, replace(f, similarity=0.8)),
        "specificity": Assessment(True, replace(f, margin=-0.1)),
        "numbers": Assessment(True, replace(f, missing_numbers=0.5)),
        "empty": Assessment(True, replace(f, empty=True)),
        "loops": Assessment(True, replace(f, repetition_rate=0.6)),
    }[reason]
    trial = replace(
        trial, review=Review("early", (changed, *trial.review.rows[1:]))
    )
    result = ExitReview().decide([old], [trial])
    assert result.selected == "old"
    assert reason in result.comparisons[0].reasons


def test_a_language_swap_at_equal_accuracy_is_visible() -> None:
    old = panel("old", 0.6)
    early = panel("early", 0.1)
    miss = panel("failed", 0.1, False).review.rows[0]
    old = replace(old, review=Review("old", (miss, *old.review.rows[1:])))
    early = replace(
        early, review=Review("early", (*early.review.rows[:-1], miss))
    )
    item = ExitReview().decide([old], [early]).comparisons[0]
    assert item.lost == (27,) and item.recovered == (0,)
    assert "language" in item.reasons


def test_severe_repetition_precludes_language_recovery() -> None:
    old = panel("previous", 0.9, False)
    trial = panel("escaped", 0.55)
    result = ExitReview().decide([old], [trial])
    assert result.selected == "previous"
    assert result.comparisons[0].recovered == ()
    assert result.comparisons[0].unreliable == tuple(range(28))
    assert "repetitive_recovery" in result.comparisons[0].reasons


def test_equal_loop_totals_do_not_hide_a_new_failure() -> None:
    old = panel("old", 0.41)
    trial = panel("new", 0.1)
    bad = panel("bad", 0.85).review.rows[0]
    old = replace(old, review=Review("old", (bad, *old.review.rows[1:])))
    trial = replace(
        trial, review=Review("new", (*trial.review.rows[:-1], bad))
    )
    decision = ExitReview().decide([old], [trial])
    assert decision.selected == "old"
    assert decision.comparisons[0].new_loops == (27,)
    assert "loops" in decision.comparisons[0].reasons


def test_a_single_win_cannot_pass_multiple_paired_comparisons() -> None:
    old = panel("old", 0.6)
    improved = panel("early", 0.1)
    one = replace(
        improved,
        review=Review(
            "early", (improved.review.rows[0], *old.review.rows[1:])
        ),
    )
    item = ExitReview().decide([old], [one]).comparisons[0]
    assert "uncertain" in item.reasons
    assert item.probability == 0.5
    five = replace(
        improved,
        review=Review("early", improved.review.rows[:5] + old.review.rows[5:]),
    )
    assert ExitReview().decide([old], [five]).selected == "early"
    assert (
        ExitReview().decide([old], [five, panel("extra", 0.7)]).selected
        == "old"
    )


def test_reject_duplicate_misaligned_or_small_panels() -> None:
    old = panel("old", 0.6)
    trial = panel("early", 0.1)
    for keys in [old.questions[::-1], ("q",) * 28]:
        with pytest.raises(ValueError):
            ExitReview().decide([old], [replace(trial, questions=keys)])
    with pytest.raises(ValueError):
        ExitReview().decide([panel("a", 0.3, n=27)], [panel("b", 0.1, n=27)])
    with pytest.raises(ValueError):
        ExitReview().decide([], [trial])
