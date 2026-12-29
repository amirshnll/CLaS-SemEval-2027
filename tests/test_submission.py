import json
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
import torch

from steering.competition import Model, Track
from steering.decoder import Precision
from steering.parallel import Responses
from steering.portfolio import Prompt
from steering.submission import Entry, System


@pytest.mark.parametrize("model", [Model.LLAMA, Model.AYA])
@pytest.mark.parametrize("track,count", [("t1", 90), ("t2", 100), ("t3", 19)])
def test_official_entry_needs_only_official_arguments(
    model: Model, track: str, count: int, tmp_path: Path
) -> None:
    args = [
        "--model",
        model.value,
        "--track",
        track,
        "--questions-dir",
        str(tmp_path),
        "--out",
        str(tmp_path / "out"),
    ]
    if track == "t3":
        args += ["--t3-target", "ru"]
    entry = Entry.parse(args)
    assert entry.precision == Precision.BF16
    assert len(entry.track.pairs()) == count
    for s, t in entry.track.pairs():
        (tmp_path / f"{s}.txt").write_text("one?\n  two?  \n")
    system = Mock()
    system.answer.side_effect = lambda prompts: [
        " " + q.text + " " for q in prompts
    ]
    with (
        patch.object(System, "load", return_value=system),
        patch("steering.submission.Monitor"),
    ):
        entry.run()
    assert len(list(entry.out.glob("*.json"))) == count
    for s, t in entry.track.pairs():
        doc = json.loads((entry.out / f"{s}_to_{t}.json").read_text())
        assert doc["method"] == "Adaptive Activation Steering"
        assert doc["model"] == model.value and doc["track"] == track
        assert [
            (x["input"], x["original_prompt"], x["output"])
            for x in doc["results"]
        ] == [(q, q, " " + q + " ") for q in ("one?", "  two?  ")]


def test_crossfit_dispatch_keeps_order_and_default_for_unseen_questions() -> (
    None
):
    split = Mock()
    split.select.side_effect = lambda q: 0 if q == "example" else None

    def answer(batch: list[Prompt], limit: int) -> Responses:
        assert limit == 1024
        if len(batch) > 1:
            raise torch.cuda.OutOfMemoryError()
        return Responses([batch[0].text], [{}], torch.ones(1, 1))

    main, other = Mock(), Mock()
    main.generate.side_effect = answer
    other.generate.return_value = Responses(["held"], [{}], torch.ones(1, 1))
    system = System(main, (other,), split)
    rows = [Prompt("en", "sw", text) for text in ("left", "example", "right")]
    assert system.answer(rows) == ["left", "held", "right"]
    assert other.generate.call_count == 1


def test_missing_outputs_cannot_be_submitted(tmp_path: Path) -> None:
    entry = Entry(
        Model.AYA,
        Track("t3", "ja"),
        tmp_path,
        tmp_path / "out",
        Precision.FP16,
        32,
    )
    for s, t in entry.track.pairs():
        (tmp_path / f"{s}.txt").write_text("one\n")
    system = Mock()
    system.answer.return_value = []
    with (
        patch.object(System, "load", return_value=system),
        patch("steering.submission.Monitor"),
        pytest.raises(ValueError),
    ):
        entry.run()
