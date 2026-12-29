import json
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

from steering.competition import Model
from steering.decoder import Precision
from steering.portfolio import Portfolio, Prompt
from steering.routing import Selection


def routes(root: Path, model: Model) -> tuple[Path, Path]:
    path = root / "routes.json"
    lines = ["first", "second", "third", "fourth"]
    (root / "de.txt").write_text("\n".join(lines))
    options = [o for o in Selection.grid(model, 0) if o.method == "stream"]
    screen = []
    for i, option in enumerate(options):
        rows = [
            {
                "hit": i == j % 2,
                "fidelity": {
                    "similarity": 0.88,
                    "margin": 0.1,
                    "missing_numbers": 0.0,
                    "repetition_rate": 0.01,
                    "empty": False,
                },
            }
            for j in range(4)
        ]
        screen.append({"name": option.name, "rows": rows})
    path.write_text(
        json.dumps(
            {
                "model": model.value,
                "revision": model.revision,
                "precision": "fp16",
                "routes": {
                    "de_to_sw": {"screen": screen},
                    "de_to_ja": {"screen": screen},
                },
            }
        )
    )
    return path, root


def test_small_cosine_rounding_errors_do_not_discard_real_trials(
    tmp_path: Path,
) -> None:
    path, folder = routes(tmp_path, Model.LLAMA)
    record = json.loads(path.read_text())
    item = record["routes"]["de_to_sw"]["screen"][0]["rows"][0]["fidelity"]
    encoder = Mock()
    encoder.encode.return_value = torch.eye(4)
    item["similarity"] = 1.0000001192092896
    path.write_text(json.dumps(record))
    Portfolio.load(Model.LLAMA, Precision.FP16, path, folder, encoder)
    item["similarity"] = 1.01
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError):
        Portfolio.load(Model.LLAMA, Precision.FP16, path, folder, encoder)


@pytest.mark.parametrize("model", [Model.LLAMA, Model.AYA])
def test_pair_evidence_selects_matched_routes_without_leaking_calibration(
    model: Model, tmp_path: Path
) -> None:
    path, folder = routes(tmp_path, model)
    encoder = Mock()
    encoder.encode.return_value = torch.eye(4)
    portfolio = Portfolio.load(model, Precision.FP16, path, folder, encoder)
    prompts = [Prompt("de", "sw", "held out"), Prompt("de", "ja", "another")]
    choices = portfolio.select(prompts, torch.eye(4)[:2])
    expected = [o for o in Selection.grid(model, 0) if o.method == "stream"]
    assert [r.option for r in choices] == expected[:2]
    assert all(len(r.scores) == 3 for r in choices)
    assert (
        portfolio.select(prompts[::-1], torch.eye(4)[:2].flip(0))
        == choices[::-1]
    )
    with pytest.raises(ValueError, match="overlap"):
        portfolio.select([Prompt("de", "ja", "FiRst ")], torch.eye(4)[:1])
    with pytest.raises(ValueError):
        portfolio.select([Prompt("ja", "de", "unique")], torch.eye(4)[:1])
    with pytest.raises(ValueError):
        Portfolio.load(model, Precision.BF16, path, folder, encoder)


def test_calibration_rejects_missing_and_unpaired_options(
    tmp_path: Path,
) -> None:
    path, folder = routes(tmp_path, Model.AYA)
    record = json.loads(path.read_text())
    record["routes"]["de_to_sw"]["screen"][0]["rows"].pop()
    path.write_text(json.dumps(record))
    encoder = Mock()
    encoder.encode.return_value = torch.eye(4)
    with pytest.raises(ValueError):
        Portfolio.load(Model.AYA, Precision.FP16, path, folder, encoder)


def test_only_the_requested_language_can_pass_a_mixed_forecast() -> None:
    from steering.adaptive import Option
    from steering.guided_probe import GuidedProbe
    from steering.joint_policy import Choice
    from steering.semantic_policy import SemanticPolicy

    mask = torch.ones((2, 3), dtype=torch.bool)
    picks = [Choice(Option("stream", 0, 2.0), ())] * 2
    with pytest.raises(ValueError):
        GuidedProbe(mask, None, picks, Mock(), ("sw", "de"))
    policy = SemanticPolicy(continuity=True)
    gate = GuidedProbe(mask, None, picks, Mock(), ("sw", "de"), policy=policy)
    assert gate.targets == ("sw", "de")
    assert gate.choose(mask[:, 0], torch.ones(2, 10)).tolist() == [True, True]
    assert gate.predictions[0] == (None, False, True)
    with pytest.raises(ValueError):
        GuidedProbe(mask, None, picks, Mock(), ("sw",), policy=policy)
