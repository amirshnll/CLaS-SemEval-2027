import json
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
import torch

from steering.adaptive import Option
from steering.branches import Continuations
from steering.campaign import Archive, Campaign, RouteBook
from steering.competition import Corpus, Model, Track
from steering.decoder import Precision
from steering.effects import EffectModel
from steering.pulses import Frame
from steering.suite import Suite
from tests.test_effects import sample


def test_generation_resume_checks_output_and_all_input_versions(tmp_path: Path) -> None:
    key = Model.LLAMA.identity("en", "ja", "fp16")
    shelf = Archive(tmp_path / "answers", tmp_path / "receipts")
    queries = ["How?", "When?"]
    assert not shelf.finished(key, "run1")
    shelf.publish(
        key, "v6", Track("t3", "ja"), queries, ["答え", "明日"], "run1", [1.0, 0.75]
    )
    assert shelf.finished(key, "run1")
    path = tmp_path / "answers/en_to_ja.json"
    rows = json.loads(path.read_text())["results"]
    assert [row["original_prompt"] for row in rows] == queries
    assert [row["input"] for row in rows] == queries
    with pytest.raises(ValueError):
        shelf.finished(key, "run2")
    path.write_text("changed")
    with pytest.raises(ValueError):
        shelf.finished(key, "run1")


def test_track_three_is_reused_and_new_pairs_are_reported_under_the_correct_track() -> (
    None
):
    ja = Suite("all", "ja")
    pairs = ja.pairs()
    labels = [Campaign.track(ja, pair).name for pair in pairs]
    assert labels.count("t3") == 19
    assert labels.count("t1") == 81
    assert labels.count("t2") == 100
    assert Campaign.track(Suite("t1", "ja"), ("en", "ja")).name == "t1"
    with pytest.raises(ValueError):
        Campaign.track(ja, ("ja", "ja"))


def test_routebook_checks_model_identity_precision_and_required_pairs(
    tmp_path: Path,
) -> None:
    p = tmp_path / "routes.json"
    data = {
        "model": Model.AYA.value,
        "revision": Model.AYA.revision,
        "routes": {
            "en_to_ja": {"option": {"method": "stream", "layer": 4, "strength": 5.0}}
        },
    }
    p.write_text(json.dumps(data))
    (tmp_path / "run.json").write_text(json.dumps({"precision": "fp16"}))
    assert (
        RouteBook.read(p, Model.AYA, Precision.FP16, [("en", "ja")])
        .get("en", "ja")
        .strength
        == 5.0
    )
    with pytest.raises(ValueError):
        RouteBook.read(p, Model.LLAMA, Precision.FP16, [("en", "ja")])
    with pytest.raises(ValueError):
        RouteBook.read(p, Model.AYA, Precision.BF16, [("en", "ja")])
    with pytest.raises(ValueError):
        RouteBook.read(p, Model.AYA, Precision.FP16, [("en", "fa")])


def test_campaign_records_each_feedback_window_in_question_order(
    tmp_path: Path,
) -> None:
    pair = ("de", "sw")
    (tmp_path / "de.txt").write_text("eins\nzwei\ndrei\n")
    routes = RouteBook(
        {pair: Option("fixed", 20, 5.0)}, {pair: EffectModel.fit(sample()).export()}
    )
    runtime = Mock()
    runtime.device = torch.device("cpu")
    runtime.decode.side_effect = lambda ids: ["jibu"] * len(ids)
    plans = Mock()
    plans.path.return_value = tmp_path / "de.txt"
    archive = Archive(tmp_path / "answers", tmp_path / "reports")
    job = Campaign(
        runtime,
        Model.LLAMA,
        Mock(),
        "profile",
        plans,
        "v7",
        routes,
        None,
        archive,
        2,
        Precision.FP16,
        32,
    )

    def batch(scales: list[float]) -> Continuations:
        n = len(scales)
        frames = {
            step: Frame(torch.zeros(n, 5), gains, torch.ones(n, 2), torch.ones(n, 2))
            for step, gains in ((0, torch.ones(n)), (16, torch.tensor(scales)))
        }
        return Continuations(torch.ones(n, 20, dtype=torch.long), frames, {0})

    with (
        patch(
            "steering.campaign.Branches.generate",
            side_effect=[batch([0.5, 1.0]), batch([1.5])],
        ),
        patch("torch.cuda.reset_peak_memory_stats"),
        patch("torch.cuda.max_memory_allocated", return_value=0),
    ):
        job.run(Suite("t2", "ja"), [pair], Corpus(tmp_path), tmp_path / "log")
    proof = json.loads((archive.receipts / "de_to_sw.json").read_text())
    assert [row[1]["scale"] for row in proof["feedback"]] == [0.5, 1.0, 1.5]
    assert [row[1]["step"] for row in proof["feedback"]] == [16, 16, 16]
    assert "feedback" not in (archive.answers / "de_to_sw.json").read_text()


def test_incomplete_feedback_cannot_be_published(tmp_path: Path) -> None:
    key = Model.LLAMA.identity("en", "ja", "fp16")
    archive = Archive(tmp_path / "answers", tmp_path / "receipts")
    with pytest.raises(ValueError):
        archive.publish(
            key,
            "v7",
            Track("t3"),
            ["a", "b"],
            ["あ", "い"],
            "run",
            [1.0, 1.0],
            [[{"step": 0, "scale": 1.0}]],
        )
    assert not archive.finished(key, "run")
