from dataclasses import astuple, replace
from math import nan

import pytest
import torch

from steering.joint_policy import FluencyPolicy, JointPolicy, Outcome
from tests.test_joint_policy import options


def test_reliable_fluency_outweighs_a_single_optimistic_prediction() -> None:
    base = Outcome(0.8, 0.4, 0.9, 0.9, 0.3)
    stable = replace(base, fluency=0.75, repetition=0.35)
    prior = torch.tensor([astuple(base), astuple(stable), astuple(base)])
    weights = torch.zeros(2, 15)
    weights[0, 1] = 0.6
    weights[0, 6] = -0.25
    model = JointPolicy(options(), torch.zeros(2), prior, weights)
    query = torch.tensor([[1.0, 0.0]])
    assert model.choose(query)[0].option == options()[0]
    choice = model.choose(query, fluency=FluencyPolicy())[0]
    assert choice.option == options()[1]
    assert choice.estimates[0].fluency == pytest.approx(0.52)
    assert choice.estimates[1].fluency == pytest.approx(0.70)
    assert model.choose(query)[0].estimates[0].fluency == 1.0


@pytest.mark.parametrize("risk", ["compliance", "meaning"])
def test_prompt_and_calibrated_predictions_must_both_preserve_language_and_meaning(
    risk: str,
) -> None:
    first = Outcome(0.8, 0.4, 0.9, 0.9, 0.3)
    better = replace(first, fluency=0.75)
    worse = (
        replace(better, compliance=0.6)
        if risk == "compliance"
        else replace(better, meaning=0.7)
    )
    safe = (first, better)
    unsafe = (first, worse)
    policy = FluencyPolicy()
    assert policy.best(safe, safe) == 1
    assert policy.best(unsafe, safe) == 0
    assert policy.best(safe, unsafe) == 0


def test_fluency_does_not_override_relevance_or_a_high_repetition_risk() -> None:
    first = Outcome(0.8, 0.4, 0.9, 0.9, 0.3)
    scores = (
        first,
        replace(first, fluency=0.9, relevance=0.69),
        replace(first, fluency=0.95, repetition=0.41),
        replace(first, fluency=0.36, compliance=1.0, relevance=1.0),
    )
    assert FluencyPolicy().best(scores, scores) == 0
    for invalid in [nan, -0.01, 1.1, True]:
        with pytest.raises(ValueError):
            FluencyPolicy(fluency=invalid)
