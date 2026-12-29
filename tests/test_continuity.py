from dataclasses import replace

from steering.continuity import Continuity
from steering.counterfactual import Forecast, Trajectory
from steering.future_guard import Comparison, Reading
from steering.semantic_policy import SemanticPolicy


def test_a_repeated_tail_is_not_a_recovery_even_after_a_novel_opening() -> (
    None
):
    prefix = tuple(range(60))
    before = Trajectory(tuple(range(12)) + tuple(range(72, 84)), 2, False)
    after = Trajectory(tuple(range(120, 136)) + tuple(range(8)), 0, False)
    review = Comparison(
        Reading(0.9, 0.98, "sw"), Reading(0.9, 0.96, "sw"), False
    )
    proposal = Forecast(before, after)
    assert SemanticPolicy().allows(review, proposal, "sw")
    assert not Continuity(prefix).allows(review, proposal, "sw", semantic=True)
    assert not Continuity(prefix).allows(
        review, proposal, "sw", semantic=False
    )
    recovery = replace(
        proposal, treatment=replace(after, tokens=tuple(range(100, 124)))
    )
    assert Continuity(prefix).allows(review, recovery, "sw", semantic=True)


def test_short_phrases_count_across_the_boundary_and_ignore_padding() -> None:
    context = Continuity((-1, -1, 1, 2, 3, 4, 1, 2))
    assert context.hits((3, 4, 8, 7, 9, 8, 7, 9)) == (
        True,
        True,
        False,
        False,
        False,
        False,
        False,
        True,
    )


def test_weak_evidence_does_not_authorize_an_abrupt_change_of_topic() -> None:
    context = Continuity(tuple(range(24)))
    before = Trajectory(tuple(range(16)), 1, False)
    after = Trajectory(tuple(range(90, 106)), 0, False)
    review = Comparison(
        Reading(0.85, 0.95, "sw"), Reading(0.85, 0.87, "sw"), False
    )
    proposal = Forecast(before, after)
    assert not context.allows(review, proposal, "sw", semantic=True)
    mild = replace(review, treatment=Reading(0.85, 0.93, "sw"))
    assert context.allows(mild, proposal, "sw", semantic=True)
    assert not context.allows(
        replace(mild, lost_numbers=True), proposal, "sw", semantic=True
    )
    assert not context.allows(mild, proposal, "fa", semantic=True)
    assert not context.allows(
        mild, Forecast(before, before), "sw", semantic=True
    )


def test_joint_review_preserves_quality_and_language_veto() -> None:
    context = Continuity(tuple(range(12)))
    before = Trajectory(tuple(range(100, 116)), 3, False)
    after = Trajectory(tuple(range(120, 136)), 1, False)
    pair = Forecast(before, after)
    review = Comparison(
        Reading(0.9, 0.94, "sw"), Reading(0.895, 0.91, "sw"), False
    )
    assert context.allows(review, pair, "sw", semantic=False)
    assert not context.allows(review, pair, "sw", semantic=False, joint=True)
    different = replace(pair, control=replace(before, tokens=tuple(range(16))))
    assert context.allows(review, different, "sw", semantic=False, joint=True)
    assert not context.allows(
        review, different, "de", semantic=False, joint=True
    )
    assert not context.allows(
        replace(review, lost_numbers=True),
        different,
        "sw",
        semantic=False,
        joint=True,
    )
