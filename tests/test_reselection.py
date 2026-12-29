from dataclasses import replace

import pytest

from steering.guard import Review
from steering.meaning import Fidelity
from steering.ranking import Assessment
from steering.reselection import Reselection


def review(
    name: str, hits: int, n: int = 28, repeat: float = 0.0, missing: int = 0
) -> Review:
    return Review(
        name,
        tuple(
            Assessment(
                i < hits,
                Fidelity(
                    0.94, -0.02 if i < missing else 0.12, 0.0, repeat, False
                ),
            )
            for i in range(n)
        ),
    )


def test_a_short_screen_cannot_lock_in_a_failed_incumbent() -> None:
    old = review("old", 0, 4)
    borderline = review("borderline", 4, 4, 0.0315, 1)
    assert Reselection.finalists([old, review("weak", 1, 4), borderline]) == [
        "old",
        "borderline",
    ]
    with pytest.raises(ValueError):
        Reselection().decide([old, borderline])


def test_matched_long_answers_allow_one_disagreement() -> None:
    baseline = review("old", 3)
    better = review("new", 25, missing=1)
    decision = Reselection().decide([baseline, better])
    assert decision.winner == "new"
    assert decision.comparisons[0].wins == 22
    assert decision.comparisons[0].losses == 1
    assert decision.comparisons[0].reasons == ()


def test_isolated_or_unstable_gains_cannot_replace_baseline() -> None:
    old = review("old", 12)
    assert Reselection().decide([old, review("new", 13)]).winner == "old"
    challenger = review("new", 17)
    assert Reselection().decide([old, challenger]).winner == "new"
    unstable = replace(challenger, rows=challenger.rows[::-1])
    assert Reselection().decide([old, unstable]).winner == "old"


def test_confirmation_retains_repetition_and_semantic_limits() -> None:
    old = review("old", 2)
    for candidate in (
        review("loop", 28, repeat=0.15),
        review("lost", 28, missing=4),
    ):
        decision = Reselection().decide([old, candidate])
        assert decision.winner == "old"
        assert decision.comparisons[0].reasons
    good = review("new", 26)
    for damage in (
        {"empty": True},
        {"repetition_rate": 0.8},
        {"similarity": 0.1},
    ):
        rows = list(good.rows)
        for i in range(2):
            rows[i] = replace(
                rows[i], fidelity=replace(rows[i].fidelity, **damage)
            )
        assert (
            Reselection().decide([old, replace(good, rows=tuple(rows))]).winner
            == "old"
        )


def test_equal_language_accuracy_can_win_by_removing_loops() -> None:
    assert (
        Reselection()
        .decide([review("old", 26, repeat=0.56), review("new", 26)])
        .winner
        == "new"
    )


def test_correcting_the_language_is_not_penalized_as_copy_loss() -> None:
    old = Review(
        "copy",
        (Assessment(False, Fidelity(0.99, 0.06, 0.0, 0.06, False)),) * 28,
    )
    translated = Assessment(True, Fidelity(0.91, 0.03, 0.0, 0.07, False))
    candidate = Review("translation", (translated,) * 27 + old.rows[:1])
    assert Reselection().decide([old, candidate]).winner == "translation"
    unrelated = replace(
        translated, fidelity=replace(translated.fidelity, similarity=0.4)
    )
    assert (
        Reselection().decide([old, Review("bad", (unrelated,) * 28)]).winner
        == "copy"
    )
    preserved = Review(
        "prior", (replace(old.rows[0], hit=True),) * 10 + old.rows[10:]
    )
    assert (
        "similarity"
        in Reselection().decide([preserved, candidate]).comparisons[0].reasons
    )


def test_rejects_empty_unmatched_duplicate_or_invalid_evidence() -> None:
    old = review("old", 12)
    for rows in (
        [],
        [old],
        [old, old],
        [old, review("short", 2, 4)],
        [old, review("nan", 20, repeat=float("nan"))],
    ):
        with pytest.raises(ValueError):
            Reselection().decide(rows)


def test_keeps_a_second_viable_challenger_when_the_incumbent_is_failing() -> (
    None
):
    old = review("old", 3)
    weak = review("weak", 2)
    fixed = review("fixed", 25, missing=2)
    stream = review("stream", 23, missing=1)
    names = Reselection.finalists([old, fixed, stream, weak])
    assert names == ["old", "fixed", "stream"]
    assert Reselection().decide([old, fixed, stream]).winner == "stream"
    assert Reselection.finalists([review("working", 25), fixed, stream]) == [
        "working",
        "fixed",
    ]
    assert Reselection.finalists(
        [review("loops", 26, repeat=0.45), fixed, stream]
    ) == [
        "loops",
        "fixed",
        "stream",
    ]


def test_decision_flags_unresolved_pairs_instead_of_reporting_success() -> (
    None
):
    policy = Reselection()
    assert policy.decide(
        [review("old", 1), review("irrelevant", 26, missing=5)]
    ).needs_review
    assert policy.decide(
        [review("old", 28, repeat=0.65), review("other", 4)]
    ).needs_review
    assert not policy.decide(
        [review("old", 1), review("good", 28)]
    ).needs_review
