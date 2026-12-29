import json
from pathlib import Path
from unittest.mock import MagicMock, Mock

import pytest
import torch

from steering.competition import Model
from steering.decoder import Precision
from steering.exit_study import ExitStudy
from steering.language_fit import Examples
from steering.meaning import Fidelity
from steering.ranking import Assessment
from steering.recovery import Generation
from steering.retuning import Retuning
from tests.test_exit_control import monitor


def experiment() -> ExitStudy:
    runtime = MagicMock()
    runtime.device = torch.device("cpu")
    runtime.decode.return_value = ["txt"] * 14
    runtime.tokenizer.__len__.return_value = 120
    runner = Mock()
    runner.runtime = runtime
    runner.source = "de"
    runner.target = "sw"
    return ExitStudy(
        Model.LLAMA, Precision.FP16, Retuning(runner, Mock(), Mock(), 14)
    )


def state() -> dict[str, object]:
    return {
        "model": Model.LLAMA.value,
        "precision": "fp16",
        "source": "de",
        "target": "sw",
        "revision": Model.LLAMA.revision,
        "prior": 0.2,
        "questions": Examples([f"q{i}" for i in range(28)], []).fingerprints(),
        "probe": monitor().model.export(),
    }


def test_trial_preflight_rejects_leakage_and_incompatible_settings(
    tmp_path: Path,
) -> None:
    obj = experiment()
    prompts = [f"question {i}" for i in range(28)]
    route: dict[str, object] = {
        "option": {"method": "stream", "layer": 16, "strength": 3.5},
        "recovery": {"sustain": 0.35},
    }
    for rows in [
        prompts[:-1],
        ["Q1", *prompts[1:]],
        [" QUESTION 1 ", *prompts[1:]],
    ]:
        with pytest.raises(ValueError):
            obj.run(route, state(), rows, tmp_path)
    for data in [
        dict(route, feedback={}),
        dict(route, exit={}),
        {"option": route["option"]},
    ]:
        with pytest.raises(ValueError):
            obj.run(data, state(), prompts, tmp_path)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("lost", [False, True])
def test_export_requires_a_paired_improvement_without_losing_a_language(
    tmp_path: Path, lost: bool
) -> None:
    from unittest.mock import patch

    obj = experiment()
    prompts = [f"question {i}" for i in range(28)]
    route: dict[str, object] = {
        "option": {"method": "stream", "layer": 16, "strength": 3.5},
        "recovery": {"sustain": 0.35},
    }

    def score(loop: float, hit: bool = True) -> list[Assessment]:
        return [
            Assessment(hit or i != 0, Fidelity(0.9, 0.07, 0.0, loop, False))
            for i in range(28)
        ]

    frames = Generation(
        torch.ones(14, 32), torch.ones(14), [[] for _ in range(14)]
    )
    with (
        patch("steering.retuning.Retuning.answers", return_value=["raw"] * 28),
        patch("steering.recovery.Recovery.generate", return_value=frames),
        patch(
            "steering.exit_control.ExitController.readings",
            return_value=[[] for _ in range(14)],
        ),
        patch(
            "steering.selection.Evaluator.assess",
            side_effect=[
                score(0.4),
                score(0.5),
                score(0.1, not lost),
                score(0.6),
            ],
        ),
    ):
        result = obj.run(route, state(), prompts, tmp_path)
    assert ("exit" in result) == (not lost)
    assert "exit" not in route
    assert (tmp_path / "decision.json").is_file()
    assert json.loads((tmp_path / "decision.json").read_text())[
        "selected"
    ] == ("previous" if lost else "adaptive")


def test_anticipatory_comparison_separates_loop_and_language_effects() -> None:
    from steering.recovery import Recovery

    arms = ExitStudy.arms(Recovery(0.35), True)
    assert tuple(arms) == (
        "previous",
        "anticipate",
        "damped",
        "strong",
        "combined",
    )
    assert arms["previous"].recovery == arms["anticipate"].recovery
    assert (
        arms["previous"].policy is not None
        and arms["previous"].policy.preview == 0
    )
    assert arms["damped"].recovery.escape == 0.35
    assert arms["strong"].recovery.escape == 0.7
    assert arms["combined"].recovery == arms["damped"].recovery
    assert arms["combined"].policy == arms["anticipate"].policy
    assert (
        arms["anticipate"].policy is not None
        and arms["anticipate"].policy.filtered
    )
    route: dict[str, object] = {
        "option": {"method": "stream", "layer": 16, "strength": 3.5},
        "recovery": {"sustain": 0.35},
    }
    assert "exit" not in arms["strong"].export(route, state())
    assert "exit" in arms["combined"].export(route, state())
    assert "exit" not in route
    with pytest.raises(ValueError):
        ExitStudy.arms(Recovery(escape=0.35), True)


def test_multistep_arms_isolate_repetition_from_baseline() -> None:
    from steering.recovery import Recovery

    arms = ExitStudy.arms(Recovery(0.35), True, 8)
    assert tuple(arms) == (
        "previous",
        "anticipate",
        "context",
        "mild",
        "density",
    )
    audit = arms["previous"].policy
    active = arms["anticipate"].policy
    assert audit is not None and audit.horizon == 8 and audit.preview == 0
    assert active is not None and active.horizon == 8 and active.preview == 8.0
    assert arms["anticipate"].recovery == arms["previous"].recovery
    assert arms["context"].recovery.patience == 24
    assert arms["mild"].recovery.escape == 0.35
    assert arms["density"].recovery.min_matches == 16
    assert all(arms[k].policy is None for k in ("context", "mild", "density"))
    with pytest.raises(ValueError):
        ExitStudy.arms(Recovery(), True, 3)


def test_multistep_study_only_scores_warnings_on_the_unmodified_base(
    tmp_path: Path,
) -> None:
    from dataclasses import replace
    from unittest.mock import patch

    from steering.cues import TokenCues

    obj = replace(experiment(), anticipate=True, horizon=8)
    prompts = [f"question {i}" for i in range(28)]
    route: dict[str, object] = {
        "option": {"method": "base", "layer": 16, "strength": 1.0},
        "recovery": {"contrast": 0.0},
    }
    generated = Generation(
        torch.ones(14, 32, dtype=torch.long),
        torch.ones(14),
        [[] for _ in range(14)],
    )
    cues = TokenCues.build(
        [" kwa"] * 120, monitor().model.table[:, 0], "de", "sw"
    )
    frames = [
        [[{"step": 8.0, "lead": 3.0, "gain": level}] for _ in range(14)]
        for level in [0.0, 0.0, 4.0, 4.0]
    ]
    scores = [
        Assessment(True, Fidelity(0.9, 0.07, 0.0, 0.2, False)) for _ in prompts
    ]
    with (
        patch("steering.cues.TokenCues.load", return_value=cues),
        patch("steering.retuning.Retuning.answers", return_value=["raw"] * 28),
        patch("steering.recovery.Recovery.generate", return_value=generated),
        patch(
            "steering.exit_control.ExitController.readings", side_effect=frames
        ),
        patch("steering.selection.Evaluator.assess", return_value=scores),
    ):
        assert obj.run(route, state(), prompts, tmp_path) == route
    base = json.loads((tmp_path / "previous" / "onsets.json").read_text())
    trial = json.loads((tmp_path / "anticipate" / "onsets.json").read_text())
    assert base[0]["false_alarms"] == [8]
    assert trial[0]["warnings"] == []
    assert (tmp_path / "anticipate" / "trace.json").is_file()
    with pytest.raises(ValueError):
        replace(obj, model=Model.AYA).run(
            route, state(), prompts, tmp_path / "aya"
        )
