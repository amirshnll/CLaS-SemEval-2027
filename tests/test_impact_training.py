from dataclasses import replace

import pytest

from steering.impact import Intervention
from steering.impact_pairs import Pair
from steering.impact_training import GradedAnswer, ImpactTraining
from steering.meaning import Fidelity
from steering.ranking import Assessment
from tests.test_impact_plan import trained


def example(i: int) -> Pair:
    return Pair(
        f"item {i}", Intervention(220, (0.25,) * 10, False), "moja", "mbili"
    )


def grade(text: str, score: int | None, rate: float) -> GradedAnswer:
    return GradedAnswer(
        text, Assessment(True, Fidelity(0.8, 0.1, 0.0, rate, False)), score, 1
    )


def dataset() -> ImpactTraining:
    plan = trained()
    return ImpactTraining(
        plan.identity, plan.option, plan.recovery, ["unseen"]
    )


def test_only_complete_distinct_interventions_count_towards_the_minimum() -> (
    None
):
    data = dataset()
    before = grade("moja", 1, 0.7)
    after = grade("mbili", 2, 0.3)
    for i in range(299):
        data.add(example(i), before, after)
    data.add(example(299), before, replace(after, relevance=None))
    data.add(replace(example(300), treatment="moja"), before, before)
    point = Intervention(0, (), False)
    data.add(
        replace(example(301), point=point, treatment="moja"), before, before
    )
    with pytest.raises(ValueError, match="300"):
        data.fit()
    data.add(example(302), before, after)
    plan = data.fit()
    assert len(plan.rows) == 300
    assert len(plan.questions) == 303
    assert plan.rows[0].effects == pytest.approx((0, 1, 0, 0.4, 0))
    assert plan.rows[-1].features == example(302).point.features


def test_reject_leaks_duplicate_questions_and_swapped_answers() -> None:
    data = dataset()
    a, b = grade("moja", 1, 0.7), grade("mbili", 2, 0.3)
    data.add(example(0), a, b)
    for question in ("  ITEM    0 ", "unseen"):
        with pytest.raises(ValueError):
            data.add(replace(example(1), question=question), a, b)
    with pytest.raises(ValueError):
        data.add(example(2), b, a)
    with pytest.raises(ValueError):
        data.add(example(3), a, replace(b, fluency=3))
    with pytest.raises(ValueError):
        data.add(replace(example(4), point=Intervention(0, (), False)), a, b)
    with pytest.raises(ValueError):
        data.add(
            replace(example(5), point=replace(example(5).point, applied=True)),
            a,
            b,
        )
