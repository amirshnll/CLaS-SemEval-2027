import json
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

import pytest
import torch

from steering.adaptive import Option
from steering.campaign import Archive, Campaign, RouteBook
from steering.competition import Corpus, Model, Track
from steering.decoder import Precision
from steering.exit_control import ExitController, ExitPolicy
from steering.language_fit import Examples
from steering.recovery import Generation, Recovery
from steering.retuning import Retuning
from steering.suite import Suite
from tests.test_exit_control import monitor


def test_cues_are_required_only_for_the_filtered_preview() -> None:
    from steering.cues import TokenCues

    with pytest.raises(ValueError):
        ExitPolicy(filtered=True)
    policy = ExitPolicy(preview=2.0, filtered=True)
    model = monitor().model
    with pytest.raises(ValueError):
        ExitController(model, policy)
    cues = TokenCues.build(
        [" aber"] * len(model.table), model.table[:, 0], "de", "sw"
    )
    control = ExitController(model, policy, cues)
    assert control.ahead is not None
    assert control.ahead.preview.cues is cues
    with pytest.raises(ValueError):
        ExitController(model, ExitPolicy(), cues)
    with pytest.raises(ValueError):
        ExitController(
            model,
            policy,
            TokenCues.build([" aber"], torch.ones(1), "de", "sw"),
        )


def book(path: Path, floor: float = 0.4, /, **updates: object) -> RouteBook:
    pair = ("de", "sw")
    key = Model.LLAMA.identity(*pair, "fp16")
    state = (
        asdict(key)
        | {
            "questions": Examples(
                [f"q{i}" for i in range(28)], []
            ).fingerprints(),
            "prior": 0.2,
            "probe": monitor().model.export(),
        }
        | updates
    )
    route: dict[str, object] = {
        "option": asdict(Option("stream", 16, 3.5)),
        "recovery": asdict(Recovery(0.35)),
        "exit": {"forecast": state, "policy": asdict(ExitPolicy(floor))},
    }
    Retuning.save(path, Model.LLAMA, Precision.FP16, {key.pair: route})
    return RouteBook.read(
        path / "routes.json", Model.LLAMA, Precision.FP16, [pair], "predictive"
    )


def test_only_matching_continuous_recovery_can_use_a_forecast(
    tmp_path: Path,
) -> None:
    routes = book(tmp_path)
    for field in (
        "model",
        "revision",
        "precision",
        "source",
        "target",
        "questions",
    ):
        with pytest.raises(ValueError):
            book(tmp_path, **{field: "invalid"})
    with pytest.raises(ValueError):
        replace(routes, recovery={})
    with pytest.raises(ValueError):
        replace(
            routes,
            options={("de", "sw"): Option("base", 0, 1.0)},
            recovery={("de", "sw"): Recovery()},
        )
    recipe = routes.forecasts["de", "sw"]
    with pytest.raises(ValueError, match="vocabulary"):
        recipe.build(torch.device("cpu"), 98, ["de"])
    with pytest.raises(ValueError, match="overlap"):
        recipe.build(torch.device("cpu"), 120, [" Q1 "])


def test_horizon_routes_require_cues_and_accept_a_base_plan(
    tmp_path: Path,
) -> None:
    from typing import cast

    pair = ("de", "sw")
    book(tmp_path)
    path = tmp_path / "routes.json"
    data = json.loads(path.read_text())
    route = data["routes"]["de_to_sw"]
    route["option"] = asdict(Option("base", 0, 1.0))
    route["recovery"] = asdict(Recovery(contrast=0.0))
    policy = {
        "floor": 1.0,
        "low": 0.05,
        "high": 0.4,
        "preview": 0.0,
        "filtered": True,
        "horizon": 8,
    }
    route["exit"]["policy"] = policy
    path.write_text(json.dumps(data))
    routes = RouteBook.read(
        path, Model.LLAMA, Precision.FP16, [pair], "predictive"
    )
    assert routes.forecasts[pair].policy.horizon == 8
    assert ExitPolicy().horizon == 1
    for width in [True, 0, 2, 5, 8.5, 17]:
        with pytest.raises(ValueError):
            ExitPolicy(preview=2.0, filtered=True, horizon=cast(int, width))
    with pytest.raises(ValueError):
        ExitPolicy(preview=1.0, horizon=8)


@torch.inference_mode()
@pytest.mark.parametrize("method", ["base", "fixed"])
def test_multistep_precedes_steering_and_resets_per_batch(
    method: str,
) -> None:
    from steering.cues import TokenCues
    from steering.decoder import Tokens
    from steering.horizon import Horizon
    from tests.models import TestModels

    decoder = TestModels.decoder("llama", 120)
    assert decoder.model.generation_config is not None
    decoder.model.generation_config.eos_token_id = None
    correction = MagicMock()
    correction.runtime.device = torch.device("cpu")
    correction.runtime.decoder = decoder
    correction.difference.return_value = torch.ones(16)
    model = monitor().model
    cues = TokenCues.build(["日"] * 120, model.table[:, 0], "fa", "ja")
    control = ExitController(
        model, ExitPolicy(preview=0.0, filtered=True, horizon=8), cues
    )
    for count in (2, 1):
        ids = torch.tensor([[1, 2], [4, 5]])[:count]
        batch = Tokens(ids, torch.ones_like(ids))
        recipe = Recovery(contrast=0.0)
        option = Option(method, 0, 1.0)
        expected = recipe.generate(correction, batch, option, 16)
        actual = recipe.generate(correction, batch, option, 16, control)
        assert isinstance(control.ahead, Horizon)
        assert torch.equal(actual.tokens, expected.tokens)
        assert len(control.readings()) == count
        assert not any(
            m._forward_hooks or m._forward_pre_hooks
            for m in decoder.model.modules()
        )


def test_exit_trace_follows_batch_order_and_only_enters_receipts(
    tmp_path: Path,
) -> None:
    pair = ("de", "sw")
    key = Model.LLAMA.identity(*pair, "fp16")
    questions = ["eins", "zwei", "drei"]
    (tmp_path / "de.txt").write_text("\n".join(questions))
    plans = Mock()
    plans.path.return_value = tmp_path / "de.txt"
    runtime = MagicMock()
    runtime.device = torch.device("cpu")
    runtime.tokenizer.__len__.return_value = 120
    runtime.decode.side_effect = lambda tokens: ["jibu"] * len(tokens)
    archive = Archive(tmp_path / "answers", tmp_path / "receipts")
    job = Campaign(
        runtime,
        Model.LLAMA,
        Mock(),
        "profile",
        plans,
        "predictive",
        book(tmp_path),
        None,
        archive,
        2,
        Precision.FP16,
        64,
    )
    stamp = job.stamp(key, Track("t2"), questions)
    assert stamp != replace(job, routes=book(tmp_path, 1.0)).stamp(
        key, Track("t2"), questions
    )
    batches = [
        Generation(torch.ones(n, 32), torch.ones(n), [[] for _ in range(n)])
        for n in [2, 1]
    ]
    with (
        patch.object(Recovery, "generate", side_effect=batches) as generate,
        patch.object(
            ExitController,
            "readings",
            side_effect=[
                [[{"step": 8, "risk": 0.2}], []],
                [[{"step": 8, "risk": 0.9}]],
            ],
        ),
        patch("torch.cuda.reset_peak_memory_stats"),
        patch("torch.cuda.max_memory_allocated", return_value=0),
    ):
        job.run(Suite("t2", "ja"), [pair], Corpus(tmp_path), tmp_path / "log")
    first, second = [call.args[-1] for call in generate.call_args_list]
    assert isinstance(first, ExitController) and first is not second
    assert first.model is second.model
    receipt = json.loads((archive.receipts / "de_to_sw.json").read_text())
    assert receipt["exit"] == [
        [{"step": 8, "risk": 0.2}],
        [],
        [{"step": 8, "risk": 0.9}],
    ]
    assert "risk" not in (archive.answers / "de_to_sw.json").read_text()


def test_incomplete_exit_trace_cannot_be_published(tmp_path: Path) -> None:
    key = Model.LLAMA.identity("de", "sw", "fp16")
    archive = Archive(tmp_path / "answers", tmp_path / "receipts")
    with pytest.raises(ValueError):
        archive.publish(
            key,
            "predictive",
            Track("t2"),
            ["eins"],
            ["jibu"],
            "stamp",
            [1.0],
            None,
            Recovery(),
            [[]],
            [],
        )
