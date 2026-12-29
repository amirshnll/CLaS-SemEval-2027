import json
from dataclasses import asdict
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

from steering.adaptive import Option
from steering.campaign import RouteBook
from steering.competition import Model
from steering.decoder import Precision
from steering.effects import EffectModel
from steering.guard import Review
from steering.meaning import Fidelity
from steering.ranking import Assessment
from steering.retuning import Retuning
from steering.study import Study
from tests.test_effects import sample


def grade(name: str, hits: int) -> Review:
    return Review(
        name,
        tuple(
            Assessment(i < hits, Fidelity(0.9, 0.12, 0, 0.02, False))
            for i in range(28)
        ),
    )


def test_promotion_requires_improvement_over_both_competitors(
    tmp_path: Path,
) -> None:
    old = Option("stream", 16, 3.5)
    learned = EffectModel.fit(sample())
    failed = Study.route(
        Model.LLAMA,
        old,
        learned,
        [grade("current", 8), grade("fixed", 28), grade("policy", 24)],
    )
    assert failed["option"] == asdict(old)
    assert "feedback" not in failed
    passed = Study.route(
        Model.LLAMA,
        old,
        learned,
        [grade("current", 8), grade("fixed", 14), grade("policy", 24)],
    )
    Retuning.save(tmp_path, Model.LLAMA, Precision.FP16, {"de_to_sw": passed})
    path = tmp_path / "routes.json"
    pair = ("de", "sw")
    book = RouteBook.read(
        path, Model.LLAMA, Precision.FP16, [pair], "predictive"
    )
    assert book.get(*pair) == Option("fixed", 20, 5.0)
    assert book.feedback[pair] == learned.export()
    data = json.loads(path.read_text())
    data["routes"]["de_to_sw"]["option"] = asdict(old)
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        RouteBook.read(path, Model.LLAMA, Precision.FP16, [pair], "predictive")


def test_outcome_targets_keep_semantic_and_repetition_costs_separate() -> None:
    a = Assessment(True, Fidelity(0.94, 0.1, 0, 0.0, False))
    b = Assessment(True, Fidelity(0.94, 0.1, 1, 0.6, False))
    scores = Study.outcomes([a, b])
    assert scores.shape == (2, 3)
    assert scores[0, 0] > scores[1, 0]
    assert scores[0, 1] > scores[1, 1]
    assert scores[:, 2].tolist() == pytest.approx([0.0, 0.6])


def test_feedback_cannot_replace_a_stronger_retuned_route() -> None:
    old = Option("base", 10, 1.0)
    selected = Option("stream", 4, 10.0)
    model = Model.AYA
    learned = EffectModel.fit(sample())
    reviews = [
        grade("current", 2),
        grade("fixed", 12),
        grade("selected", 27),
        grade("feedback", 21),
    ]
    result = Study.route(model, old, learned, reviews, selected)
    assert result["option"] == asdict(selected)
    assert "feedback" not in result
    with pytest.raises(ValueError):
        Study.route(model, old, learned, reviews[:2] + reviews[-1:], selected)
    reviews[2] = grade("selected", 10)
    assert "feedback" in Study.route(model, old, learned, reviews, selected)


def test_selector_keeps_a_fixed_winner_without_generating_it_twice() -> None:
    old = Option("base", 10, 1.0)
    fixed = Option("fixed", 4, 10.0)
    assert Study.controls(old, fixed, fixed) == {
        "current": old,
        "fixed": fixed,
    }
    assert Study.controls(old, fixed, old) == {"current": old, "fixed": fixed}
    result = Study.route(
        Model.AYA,
        old,
        EffectModel.fit(sample()),
        [grade("current", 4), grade("fixed", 27), grade("feedback", 24)],
        fixed,
    )
    assert result["option"] == asdict(fixed)
    assert "feedback" not in result


def test_pair_windows_across_batches_and_skip_finished_prompts(
    tmp_path: Path,
) -> None:
    from steering.branches import Branches, Continuations
    from steering.pulses import Frame

    branches = Mock(spec=Branches)
    branches.runtime = Mock()
    branches.runtime.decode.side_effect = lambda tokens: ["x"] * len(tokens)
    branches.runtime.device = torch.device("cpu")
    tokens = torch.ones(6, 23, dtype=torch.long)
    tokens[3:, 10:] = 0
    frame = Frame(
        torch.ones(6, 5), torch.ones(6), torch.ones(6, 2), torch.ones(6, 2)
    )
    branches.generate.return_value = Continuations(tokens, {16: frame}, {0})
    evaluator = Mock()
    evaluator.assess.return_value = list(grade("mock", 12).rows[:12])
    evaluator.detector.identify.return_value = "sw"
    study = Study(branches, evaluator, 2)
    result = study.intervene(["a", "b", "c", "d"], Mock(), 16, tmp_path)
    assert result.states.shape == (2, 5)
    assert result.questions is not None
    assert result.questions.tolist() == [0, 2]
    assert branches.generate.call_args_list[1].args[0] == [
        "c",
        "c",
        "c",
        "d",
        "d",
        "d",
    ]
    rows = json.loads((tmp_path / "pulse_16" / "samples.json").read_text())
    assert len(rows) == 12
    assert {r["question"] for r in rows if r["active"]} == {0, 2}
    assert [r["factor"] for r in rows[:3]] == [1.0, 0.5, 1.5]


def test_feedback_uses_identical_padding_groups_to_the_fixed_baseline(
    tmp_path: Path,
) -> None:
    from steering.effects import Feedback

    tuning = Mock(spec=Retuning)
    tuning.batch = 4
    tuning.answers.side_effect = lambda prompts, limit, option: prompts
    branches = Mock()
    branches.reference.layer = 4
    branches.reference.strength = 10.0
    branches.runtime.decode.side_effect = lambda tokens: tokens

    def generate(prompts: list[str], policy: Feedback, limit: int) -> Mock:
        result = Mock()
        result.tokens = prompts
        result.readings.return_value = [[] for _ in prompts]
        return result

    branches.generate.side_effect = generate
    evaluator = Mock()
    evaluator.assess.return_value = list(grade("mock", 6).rows[:6])
    prompts = list("abcdef")
    Study(branches, evaluator, 2).validate(
        tuning,
        Option("base", 0, 1.0),
        Feedback(EffectModel.fit(sample())),
        prompts,
        tmp_path,
    )
    assert [c.args[0] for c in branches.generate.call_args_list] == [
        list("abcd"),
        list("ef"),
    ]
    assert (
        json.loads((tmp_path / "validation" / "feedback.json").read_text())[
            "answers"
        ]
        == prompts
    )


def test_short_answers_cannot_inflate_the_number_of_training_questions(
    tmp_path: Path,
) -> None:
    from unittest.mock import patch

    from steering.branches import ComparisonSet
    from steering.repair import RecoveryTrial
    from steering.selection import Development

    branches = Mock()
    branches.reference.layer = 4
    branches.reference.strength = 10.0
    evaluator = Mock()
    evaluator.assess.return_value = list(grade("mock", 18).rows)
    tuning = Mock(spec=Retuning)
    tuning.answers.side_effect = lambda items, limit, option: items
    study = Study(branches, evaluator, 7)
    checks = ComparisonSet(
        torch.zeros(26, 5), torch.zeros(26, 2, 3), torch.arange(26)
    )
    data = Development(
        [f"screen {i}" for i in range(28)], [f"confirm {i}" for i in range(28)]
    )
    option = Option("stream", 4, 5.0)
    selected = Option("base", 10, 1.0)
    rivals = [grade(k, 12) for k in RecoveryTrial(Model.AYA, selected).arms()]
    with (
        patch.object(Study, "intervene", return_value=checks),
        patch.object(RecoveryTrial, "evaluate", return_value=rivals),
        patch.object(EffectModel, "fit", wraps=EffectModel.fit) as fit,
    ):
        study.run(tuning, Model.AYA, option, data, tmp_path, selected, "basic")
    fit.assert_not_called()
    branches.generate.assert_not_called()
    result = json.loads((tmp_path / "decision.json").read_text())
    assert result["option"] == asdict(selected)
    assert result["feedback_skipped"] == "insufficient_questions"
    assert result["active_questions"] == 26
    assert [r["name"] for r in result["validation"]] == [
        "current",
        "fixed",
        "selected",
    ]
    assert result["recovery_trial"]["winner"] is None
    assert not (tmp_path / "parameters.json").exists()
