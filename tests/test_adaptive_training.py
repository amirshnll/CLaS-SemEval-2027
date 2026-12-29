from dataclasses import replace
from unittest.mock import Mock

import pytest
import torch

from steering.adaptive_training import AdaptiveTraining
from steering.impact import Intervention
from steering.impact_pairs import Pair
from tests.test_impact_training import grade
from tests.test_joint_effect import plan


def training() -> AdaptiveTraining:
    config = plan()
    assert config.adaptation is not None
    return AdaptiveTraining(
        replace(config, adaptation=None),
        config.adaptation.study.options,
        {r.question: (True, True) for r in config.rows},
    )


def test_fit_pairs_questions_and_skips_incomplete_quality_targets() -> None:
    data = training()
    before = grade("a", 1, 0.6)
    after = grade("b", 2, 0.3)
    for i in range(32):
        for j, option in enumerate(data.options):
            q = Pair(
                f"test {i}", Intervention(200, (0.2,) * 10, False), "a", "b"
            )
            data.add(
                option,
                q,
                replace(before, fluency=None) if (i, j) == (1, 1) else before,
                after,
            )
    encoder = Mock()
    encoder.encode.return_value = torch.eye(31)
    config = data.fit(encoder)
    assert config.adaptation is not None
    assert len(config.adaptation.study.trials) == 31
    assert len(config.adaptation.labels) == 363
    assert config.refinement is None
    assert config.adaptation.study.trials[0].outcomes[0].relevance == 0.5
    with pytest.raises(ValueError):
        data.add(option, q, before, after)


def test_training_can_calibrate_from_held_out_topics() -> None:
    data = training()
    before = grade("a", 1, 0.6)
    after = grade("b", 2, 0.3)
    for i in range(36):
        for option in data.options:
            data.add(
                option,
                Pair(
                    f"test {i}",
                    Intervention(200, (0.2,) * 10, False),
                    "a",
                    "b",
                ),
                before,
                after,
            )
    encoder = Mock()
    encoder.encode.return_value = torch.eye(36)
    topics = {key: str(i // 2) for i, key in enumerate(data.prompts)}
    config = data.fit(encoder, topics=topics)
    assert config.refinement is not None
    assert config.refinement.fluency.fluency == 0.2
    assert (
        config.adaptation is not None
        and len(config.adaptation.study.trials) == 36
    )


def test_refuse_new_questions_swapped_answers_and_unpaired_actions() -> None:
    data = training()
    a, b = grade("a", 1, 0.5), grade("b", 2, 0.2)
    point = Intervention(110, (0.2,) * 10, False)
    with pytest.raises(ValueError):
        data.add(data.options[0], Pair("reserved", point, "a", "b"), a, b)
    row = Pair("test 1", point, "a", "b")
    with pytest.raises(ValueError):
        data.add(data.options[0], row, b, a)
    data.add(data.options[0], row, a, b)
    with pytest.raises(ValueError):
        data.fit(Mock())
