from pathlib import Path

import pytest

from steering.cli import Command
from steering.competition import Model
from steering.decoder import Precision


class TestCommand:
    def test_competition_arguments_and_defaults(self) -> None:
        command = Command.parse(
            [
                "generate",
                "--track",
                "t3",
                "--t3-target",
                "ja",
                "--questions-dir",
                "questions",
                "--out",
                "answers",
                "--model",
                Model.LLAMA,
            ]
        )
        assert command.precision == Precision.BF16
        assert command.limit == 1024
        assert len(command.pairs()) == 19
        assert command.out == Path("answers")

    def test_calibration_selects_requested_pair(self) -> None:
        command = Command.parse(
            [
                "prepare",
                "--model",
                Model.AYA,
                "--track",
                "t2",
                "--source",
                "en",
                "--target",
                "fa",
                "--calibration-dir",
                "prompts",
            ]
        )
        assert command.pairs() == [("en", "fa")]

    def test_invalid_pair_fails_before_model_load(self) -> None:
        with pytest.raises(ValueError):
            Command.parse(
                [
                    "prepare",
                    "--model",
                    Model.AYA,
                    "--track",
                    "t2",
                    "--target",
                    "ja",
                    "--calibration-dir",
                    "q",
                ]
            ).pairs()

    def test_all_plans_required_before_loading_weights(
        self, tmp_path: Path
    ) -> None:
        command = Command.parse(
            [
                "generate",
                "--track",
                "t2",
                "--model",
                Model.LLAMA,
                "--questions-dir",
                "q",
                "--out",
                "a",
                "--plans",
                str(tmp_path),
            ]
        )
        with pytest.raises(FileNotFoundError, match="100"):
            command.run()
