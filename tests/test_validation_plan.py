from steering.competition import Track
from steering.validation import Evaluation


def test_full_coverage_and_no_duplicate_work() -> None:
    plan = Evaluation()
    members = [key for step in plan.stages for key in plan.keys(step)]
    assert len(set(members)) == len(members) == 15400
    assert {q for s, t, q in members} == set(range(70))
    assert len(plan.keys(plan.stages[0])) == 220
    assert all(40 <= i < 70 for s, t, i in plan.keys(plan.stages[0]))
    assert len({(s, t) for s, t, i in plan.keys(plan.stages[0])}) == 220
    for target in ("de", "ja", "ru"):
        assert all(
            (s, t, i) in set(members)
            for s, t in Track("t3", target).pairs()
            for i in [0, 69]
        )


def test_grouping_keeps_translation_partitions_separate() -> None:
    plan = Evaluation()
    for stage in plan.stages:
        jobs = plan.keys(stage)
        assert len({min(i // 10, 4) for s, t, i in jobs}) == 1
