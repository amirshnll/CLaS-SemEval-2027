import json
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
import torch

from steering.cli import Command
from steering.competition import Corpus, Model, Track
from steering.deployment import Deployment
from steering.parallel import Responses, Schedule


def test_generation_can_explicitly_request_an_adaptive_bundle(tmp_path: Path) -> None:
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
