from dataclasses import replace
from math import nan

import pytest
import torch

from steering.adaptive import Option
from steering.joint_policy import Outcome, PromptStudy, PromptTrial
from steering.response_effect import Observation


def options() -> tuple[Option, ...]:
    return (
        Option("stream", 16, 3.5),
        Option("stream", 15, 3.0),
        Option("stream", 15, 3.5),
    )


def study() -> PromptStudy:
    good = Outcome(1.0, 1.0, 0.9, 1.0, 0.1)
    bad = Outcome(0.0, 0.0, 0.5, 0.0, 0.8)
    rows = []
    for i in range(36):
        j = i % 3
        features = tuple(float(k == j) for k in range(3))
        rows.append(
            PromptTrial(
                Observation.fingerprint(f"test {i}"),
                features,
                tuple(good if k == j else bad for k in range(3)),
            )
        )
    return PromptStudy(options(), tuple(rows))


def test_joint_regression_selects_layer_and_strength_by_question() -> None:
    data = study()
    model = data.fit(torch.device("cpu"))
    queries = torch.eye(3)
    decisions = model.choose(queries)
    assert [r.option for r in decisions] == list(options())
    assert model.choose(queries.flip(0)) == decisions[::-1]
    for i, decision in enumerate(decisions):
        score = decision.estimates[i]
        assert score.compliance > 0.95 and score.meaning > 0.85
        assert score.relevance > 0.95 and score.fluency > 0.95
        assert score.repetition < 0.15
        assert len(decision.estimates) == 3


def test_a_nonrepetitive_answer_is_not_enough_if_language_or_meaning_collapses() -> (
    None
):
    balanced = Outcome(0.65, 0.65, 0.84, 0.9, 0.35)
    wrong = Outcome(1.0, 1.0, 0.95, 0.05, 0.0)
    irrelevant = Outcome(1.0, 1.0, 0.47, 1.0, 0.0)
    assert Outcome.best((balanced, wrong, irrelevant)) == 0
    assert Outcome.best((balanced, balanced, balanced)) == 0


def test_training_rejects_unpaired_options_invalid_features_and_duplicate_prompts() -> (
    None
):
    data = study()
    row = data.trials[0]
    with pytest.raises(ValueError):
        replace(data, trials=data.trials * 2)
    with pytest.raises(ValueError):
        replace(data, options=options()[:2])
    with pytest.raises(ValueError):
        replace(data, trials=(replace(row, features=(nan, 0.0, 0.0)), *data.trials[1:]))
    with pytest.raises(ValueError):
        replace(row.outcomes[0], compliance=1.1)
    with pytest.raises(ValueError):
        data.fit(torch.device("cpu")).choose(torch.zeros(1, 3))
