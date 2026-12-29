import json
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
import torch

from steering.cli import Command
from steering.competition import Corpus, Model, Track
from steering.deployment import Deployment
from steering.parallel import Responses, Schedule


def test_echo_control_requires_opt_in_and_llama_boundary() -> None:
    args = [
        "generate",
        "--track",
        "t2",
        "--questions-dir",
        "questions",
        "--adaptive-dir",
        "bundle",
        "--out",
        "answers",
        "--model",
        Model.LLAMA.value,
        "--llama-fluency",
        "--self-correcting",
    ]
    echo = ["--llama-echo", "sw/echo.safetensors"]
    with patch.object(Deployment, "run") as run:
        with pytest.raises(ValueError, match="boundary"):
            Command.parse([*args, *echo]).run()
        run.assert_not_called()
        Command.parse([*args, "--llama-boundary"]).run()
        assert run.call_args.kwargs["echo_path"] is None
        Command.parse([*args, "--llama-boundary", *echo]).run()
        assert run.call_args.kwargs["echo_path"] == Path("sw/echo.safetensors")


def test_llama_boundary_generation_requires_both_adaptive_controls() -> None:
    args = [
        "generate",
        "--track",
        "t2",
        "--questions-dir",
        "questions",
        "--adaptive-dir",
        "bundle",
        "--out",
        "answers",
        "--model",
    ]
    controls = ["--self-correcting", "--llama-fluency"]
    with patch.object(Deployment, "run") as run:
        for model, flags in [
            (Model.AYA, controls),
            (Model.LLAMA, controls[1:]),
            (Model.LLAMA, controls[:1]),
        ]:
            with pytest.raises(ValueError, match="Llama"):
                Command.parse(
                    [*args, model.value, *flags, "--llama-boundary"]
                ).run()
        run.assert_not_called()
        Command.parse([*args, Model.LLAMA.value, *controls]).run()
        assert run.call_args.kwargs["boundary"] is False
        Command.parse(
            [*args, Model.LLAMA.value, *controls, "--llama-boundary"]
        ).run()
        assert run.call_args.kwargs["boundary"] is True


@pytest.mark.parametrize(
    "enabled,echo", [(False, False), (True, False), (True, True)]
)
def test_boundary_runs_are_identified_without_changing_answers(
    tmp_path: Path, enabled: bool, echo: bool
) -> None:
    (tmp_path / "de.txt").write_text("Frage\n")
    schedule = Schedule(Corpus(tmp_path), [("de", "sw")])
    runner = Mock(boundary=enabled, echo=Mock() if echo else None)
    runner.portfolio.model = Model.LLAMA
    runner.generate.return_value = Responses(
        [" Habari "], [{"boundary_applied": enabled}], torch.ones(1, 3)
    )
    out = tmp_path / "answers"
    Deployment(runner).publish(
        schedule, Track("t2"), out, tmp_path / "metrics", 1, 1024
    )
    data = json.loads((out / "de_to_sw.json").read_text())
    assert data["method"] == "Adaptive Activation Steering"
    assert data["results"][0]["output"] == " Habari "


@pytest.mark.parametrize("model", [Model.LLAMA, Model.AYA])
def test_closed_loop_is_explicit_and_needs_calibration(model: Model) -> None:
    args = [
        "generate",
        "--model",
        model.value,
        "--track",
        "t1",
        "--questions-dir",
        "questions",
        "--out",
        "answers",
    ]
    with patch.object(Deployment, "run") as run:
        with pytest.raises(ValueError, match="adaptive"):
            Command.parse([*args, "--self-correcting"]).run()
        run.assert_not_called()
        args += ["--adaptive-dir", "bundle"]
        Command.parse(args).run()
        assert run.call_args.kwargs["self_correcting"] is False
        Command.parse([*args, "--self-correcting"]).run()
        assert run.call_args.kwargs["self_correcting"] is True


def test_fluency_control_requires_llama_and_a_calibrated_bundle() -> None:
    args = [
        "generate",
        "--track",
        "t1",
        "--questions-dir",
        "questions",
        "--out",
        "answers",
        "--llama-fluency",
        "--model",
    ]
    bundle = ["--adaptive-dir", "bundle"]
    with patch.object(Deployment, "run") as generate:
        with pytest.raises(ValueError, match="adaptive"):
            Command.parse([*args, Model.LLAMA.value]).run()
        with pytest.raises(ValueError, match="Llama"):
            Command.parse([*args, Model.AYA.value, *bundle]).run()
        generate.assert_not_called()
        Command.parse([*args, Model.LLAMA.value, *bundle]).run()
        assert generate.call_args.kwargs["fluency"] is True
        Command.parse(
            [*args, Model.LLAMA.value, *bundle, "--no-llama-fluency"]
        ).run()
        assert generate.call_args.kwargs["fluency"] is False


def test_generation_can_explicitly_request_an_adaptive_bundle(
    tmp_path: Path,
) -> None:
    cmd = Command.parse(
        [
            "generate",
            "--model",
            Model.AYA.value,
            "--track",
            "t2",
            "--source",
            "de",
            "--target",
            "sw",
            "--questions-dir",
            "inputs",
            "--adaptive-dir",
            "bundle",
            "--out",
            str(tmp_path),
            "--reports",
            str(tmp_path / "metrics"),
        ]
    )
    assert cmd.limit == 1024
    with patch.object(Deployment, "run") as generate:
        cmd.run()
        generate.assert_called_once()
        assert generate.call_args.kwargs["fluency"] is False
    assert cmd.adaptive_dir == Path("bundle")


def test_export_preserves_original_question_order_and_whitespace(
    tmp_path: Path,
) -> None:
    (tmp_path / "de.txt").write_text("first\nsecond\n")
    schedule = Schedule(Corpus(tmp_path), [("de", "fa"), ("de", "sw")])
    runner = Mock()
    runner.portfolio.model = Model.LLAMA
    runner.generate.side_effect = [
        Responses([" a ", " b ", " c "], [{}, {}, {}], torch.ones(3, 8)),
        Responses([" d "], [{}], torch.ones(1, 8)),
    ]
    run = Deployment(runner)
    out = tmp_path / "out"
    run.publish(schedule, Track("t2"), out, tmp_path / "metrics", 3, 1024)
    for name, expected in [("fa", [" a ", " c "]), ("sw", [" b ", " d "])]:
        document = json.loads((out / f"de_to_{name}.json").read_text())
        rows = document["results"]
        assert [x["output"] for x in rows] == expected
        assert [x["original_prompt"] for x in rows] == ["first", "second"]
        assert all(r["input"] == r["original_prompt"] for r in rows)
    with pytest.raises(FileExistsError):
        run.publish(schedule, Track("t2"), out, tmp_path / "again", 3, 1024)
