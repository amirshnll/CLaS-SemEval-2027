from dataclasses import replace

import pytest

from steering.joint_policy import PromptStudy
from steering.refinement import Refinement
from tests.test_joint_policy import study


def test_topic_calibration_preserves_predictable_metrics_and_pools_constant_targets() -> (
    None
):
    data = study()
    groups = {r.question: str(i // 2) for i, r in enumerate(data.trials)}
    trials = tuple(
        replace(
            r,
            outcomes=tuple(
                replace(o, fluency=0.5, repetition=0.25) for o in r.outcomes
            ),
        )
        for r in data.trials
    )
    policy = Refinement.fit(PromptStudy(data.options, trials), groups)
    assert policy.fluency.relevance == 0.6
    assert policy.fluency.meaning == 0.6
    assert policy.fluency.fluency == 0.2
    assert policy.fluency.repetition == 0.2
    assert Refinement.fit(PromptStudy(data.options, trials[::-1]), groups) == policy


def test_calibration_rejects_missing_topics_and_unusable_partitions() -> None:
    data = study()
    for topics in [
        {},
        {r.question: "one" for r in data.trials},
        {r.question: str(i % 3) for i, r in enumerate(data.trials)},
    ]:
        with pytest.raises(ValueError):
            Refinement.fit(data, topics)
