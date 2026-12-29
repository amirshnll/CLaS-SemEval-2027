from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

from steering.adaptive import Option
from steering.campaign import RouteBook
from steering.competition import Model
from steering.decoder import Precision
from steering.guard import Review
from steering.recovery import Generation
from steering.repair import RecoveryTrial
from steering.retuning import Retuning
from tests.test_study import grade


def control(label: str, hits: int, repeat: float = 0.1) -> Review:
    rows = grade(label, hits).rows
    return Review(
        label,
        tuple(
            replace(r, fidelity=replace(r.fidelity, repetition_rate=repeat))
            for r in rows
        ),
    )


def test_recovery_must_preserve_language_and_improve_over_every_control(
    tmp_path: Path,
) -> None:
    pair = ("de", "sw")
    option = Option("stream", 16, 3.5)
    trial = RecoveryTrial(Model.LLAMA, option)
    controls = [
        control("current", 26, 0.65),
        control("fixed", 14, 0.50),
        control("feedback", 15, 0.49),
    ]
    reviews = [control(k, 19, 0.15) for k in trial.arms()]
    original: dict[str, object] = {"option": asdict(option)}
    failed = trial.resolve(original, controls, reviews)
    assert "recovery" not in failed
    assert failed["option"] == original["option"]
    assert "recovery" not in original
    reviews[2] = control("combined", 28, 0.1)
    passed = trial.resolve(original, controls, reviews)
    Retuning.save(tmp_path, Model.LLAMA, Precision.FP16, {"de_to_sw": passed})
    book = RouteBook.read(
        tmp_path / "routes.json",
        Model.LLAMA,
        Precision.FP16,
        [pair],
        "predictive",
    )
    assert book.recovery[pair] == trial.arms()["combined"].recovery
    assert book.get(*pair) == option
    blocked = trial.resolve(
        original, [*controls[:2], control("feedback", 28)], reviews
    )
    assert "recovery" not in blocked


def test_extended_trial_keeps_stable_reference_and_rejected_route() -> None:
    import json

    option = Option("stream", 16, 3.5)
    trial = RecoveryTrial(Model.LLAMA, option, extended=True)
    experiments = trial.arms()
    assert len(experiments) == 7
    assert experiments["stable"].recovery.stable
    assert experiments["initial"].recovery.sustain == 0
    assert experiments["moderate"].recovery.sustain == 0.55
    assert (
        experiments["stable"].recovery.sustain
        == experiments["combined"].recovery.sustain
    )
    controls = [
        control("current", 26, 0.65),
        control("fixed", 14, 0.50),
        control("feedback", 15, 0.49),
    ]
    candidates = [control(name, 25, 0.1) for name in experiments]
    original: dict[str, object] = {"option": asdict(option)}
    outcome = trial.resolve(original, controls, candidates)
    report = json.loads(json.dumps(outcome))["recovery_trial"]
    assert report["policy"]["uncertainty"] == 2.46
    assert report["winner"] is None
    assert report["needs_review"]
    assert outcome["option"] == original["option"]
    candidates[-1] = control("moderate", 27, 0.05)
    outcome = trial.resolve(original, controls, candidates)
    assert outcome["recovery"] == asdict(experiments["moderate"].recovery)
    assert not json.loads(json.dumps(outcome))["recovery_trial"][
        "needs_review"
    ]


def test_recovery_does_not_promote_incomplete_or_unmatched_evidence() -> None:
    trial = RecoveryTrial(Model.AYA, Option("base", 16, 1.0))
    controls = [
        control("current", 12),
        control("fixed", 20),
        control("feedback", 20),
    ]
    reviews = [control(k, 28) for k in trial.arms()]
    assert trial.arms()["combined"].option == Option("fixed", 4, 10.0)
    for missing in (reviews[:-1], reviews[::-1], [*reviews[:-1], reviews[0]]):
        with pytest.raises(ValueError):
            trial.resolve({}, controls, missing)
    with pytest.raises(ValueError):
        trial.resolve({}, controls[:2], reviews)
    with pytest.raises(ValueError):
        trial.resolve(
            {},
            controls,
            [*reviews[:-1], replace(reviews[-1], rows=reviews[-1].rows[:20])],
        )


def test_recovery_study_preserves_batches_and_limiting_conditions(
    tmp_path: Path,
) -> None:
    from unittest.mock import patch

    trial = RecoveryTrial(Model.LLAMA, Option("stream", 16, 3.5))
    tuning = Mock(spec=Retuning)
    tuning.batch = 2
    tuning.correction = Mock()
    runtime = tuning.correction.runtime
    runtime.encode.side_effect = lambda items: items
    runtime.decode.side_effect = lambda ids: ["x"] * len(ids)
    evaluator = Mock()
    evaluator.assess.return_value = grade("mock", 5).rows[:5]

    def produce(
        runner: object, tokens: list[str], option: Option, limit: int
    ) -> Generation:
        n = len(tokens)
        return Generation(
            torch.ones(n, 32), torch.ones(n), [[] for _ in tokens]
        )

    with patch(
        "steering.recovery.Recovery.generate", side_effect=produce
    ) as generate:
        reviews = trial.evaluate(
            tuning, evaluator, Mock(), list("abcde"), tmp_path
        )
    assert [r.name for r in reviews] == list(trial.arms())
    assert [call.args[1] for call in generate.call_args_list] == [
        list("ab"),
        list("cd"),
        ["e"],
    ] * 4
    assert all(call.args[-1] == 1024 for call in generate.call_args_list)
