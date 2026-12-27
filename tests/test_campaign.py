import json
from pathlib import Path

import pytest

from steering.campaign import Archive, Campaign, RouteBook
from steering.competition import Model, Track
from steering.decoder import Precision
from steering.suite import Suite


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
