from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
import torch

from steering.adaptive import Option
from steering.answer_model import Expectation
from steering.channels import Atlas
from steering.competition import Corpus, Model
from steering.decoder import Precision, Runtime, Tokens
from steering.moments import Profiles
from steering.parallel import Parallel, Schedule
from steering.portfolio import Portfolio, Prompt
from tests.models import TestModels
from tests.test_portfolio import routes


@pytest.mark.parametrize(
    "model,architecture", [(Model.LLAMA, "llama"), (Model.AYA, "cohere2")]
)
def test_closed_loop_uses_real_cached_steps_and_leaves_baseline_clean(
    tmp_path: Path, model: Model, architecture: str
) -> None:
    torch.manual_seed(47)
    path, folder = routes(tmp_path, model)
    encoder = Mock()
    encoder.encode.return_value = torch.eye(4)
    portfolio = Portfolio.load(model, Precision.FP16, path, folder, encoder)
    portfolio = replace(
        portfolio,
        options=tuple(Option("stream", 0, float(i + 1)) for i in range(3)),
    )
    prompts = [Prompt("de", "sw", "held out"), Prompt("de", "ja", "held out")]
    encoder.encode.side_effect = lambda texts: torch.eye(4)[:1].expand(
        len(texts), -1
    )
    states = torch.randn(3, 2, 16)
    rates = torch.zeros(3, 2, 32)
    rates[torch.arange(3), 0, torch.arange(3)] = 0.99
    profiles = Profiles(
        ("de", "sw", "ja"),
        states,
        rates,
        rates,
        states.unsqueeze(2),
        (400,) * 3,
    )
    decoder = TestModels.decoder(architecture, 64)
    assert decoder.model.generation_config is not None
    decoder.model.generation_config.eos_token_id = None
    rt = Runtime(decoder, Mock(), torch.device("cpu"))
    predictor = Mock(model=model)
    predictor.predict.return_value = [Expectation(0.9, 0.9, 0.9, 0.1)] * 2
    detector = Mock()
    detector.identify.return_value = "de"
    base = Parallel(rt, profiles, encoder, detector, portfolio, predictor)
    active = replace(base, atlas=Atlas.rank(profiles, 1))
    ids = torch.tensor([[3, 4, 1], [3, 4, 1]])
    batch = Tokens(
        ids, torch.ones_like(ids), torch.tensor([[True, True, False]] * 2)
    )
    with (
        patch.object(Runtime, "encode", return_value=batch),
        patch.object(
            Runtime, "decode", return_value=["Eine deutsche Antwort"] * 2
        ),
    ):
        baseline = base.generate(prompts, 36)
        changed = active.generate(prompts, 36)
        restored = base.generate(prompts, 36)
    assert torch.equal(restored.tokens, baseline.tokens)
    assert torch.equal(changed.tokens[:, :25], baseline.tokens[:, :25])
    assert changed.work is not None
    assert changed.work.encoded == 1 and changed.work.reused == 1
    assert changed.work.questions == 1
    assert baseline.work is not None and baseline.work.questions == 2
    assert all(
        t["corrections"] and t["neuron_changes"] != 0 for t in changed.traces
    )
    assert all("corrections" not in t for t in baseline.traces)
    assert all(
        not m._forward_hooks and not m._forward_pre_hooks
        for m in decoder.model.modules()
    )


def test_fluency_preserves_initial_steering_and_recovery_interval() -> None:
    from steering.parallel import FluentRecovery
    from steering.recovery import Recovery

    original = Recovery(0.35, 0.8, 24, True, 0.7, 0, 16)
    policy = FluentRecovery()
    history = policy.history(2, torch.device("cpu"), set())
    assert history.early
    for step in range(1, 81):
        history.observe(torch.tensor([step, step]))
        assert torch.equal(policy.scale(history), original.scale(history))
    for i in range(20):
        history.observe(torch.tensor([9, 81 + i]))
    assert policy.scale(history).tolist() == pytest.approx([0.0, 0.35])
    for i in range(1, 101):
        history.observe(torch.tensor([100 + i, 100 + i]))
        if i == 12:
            assert policy.scale(history).tolist() == pytest.approx(
                [0.035, 0.35]
            )
        rows = torch.tensor([1, 0, 1])
        assert torch.equal(
            policy.scale(history.fork(rows)), policy.scale(history)[rows]
        )
    assert torch.equal(policy.scale(history), original.scale(history))


def test_legacy_recovery_is_available_and_aya_remains_unchanged() -> None:
    from steering.parallel import FluentRecovery
    from steering.recovery import Recovery

    assert Parallel.policy(Model.LLAMA, True) == FluentRecovery()
    assert Parallel.policy(Model.LLAMA, False) == Recovery(
        0.35, 0.8, 24, True, 0.7, 0, 16
    )
    assert (
        Parallel.policy(Model.AYA, True)
        == Parallel.policy(Model.AYA, False)
        == Recovery(0.55, 0.8, 24, True, 0.7, 0, 16)
    )


def test_workload_preserves_order_for_different_question_counts(
    tmp_path: Path,
) -> None:
    (tmp_path / "fr.txt").write_text("a\nb\nc\n")
    (tmp_path / "de.txt").write_text("x\ny\n")
    pairs = [("de", "sw"), ("fr", "ja"), ("de", "ja")]
    task = Schedule(Corpus(tmp_path), pairs)
    batches = list(task.batches(4))
    assert [len(batch) for batch in batches] == [4, 3]
    assert [x.text for batch in batches for x in batch] == [
        "x",
        "a",
        "x",
        "y",
        "b",
        "y",
        "c",
    ]
    with pytest.raises(ValueError):
        list(task.batches(0))
    with pytest.raises(ValueError):
        list(Schedule(Corpus(tmp_path), pairs * 2).batches(4))


@pytest.mark.parametrize(
    "model,architecture", [(Model.LLAMA, "llama"), (Model.AYA, "cohere2")]
)
def test_parallel_decoder_uses_per_row_targets_and_raw_outputs(
    tmp_path: Path, model: Model, architecture: str
) -> None:
    path, folder = routes(tmp_path, model)
    encoder = Mock()
    encoder.encode.return_value = torch.eye(4)
    portfolio = Portfolio.load(model, Precision.FP16, path, folder, encoder)
    prompts = [Prompt("de", "sw", "held out"), Prompt("de", "ja", "another")]
    encoder.encode.return_value = torch.eye(4)[:2]
    states = torch.randn(3, 2, 16)
    profiles = Profiles(
        ("de", "sw", "ja"),
        states,
        states,
        torch.zeros_like(states),
        states.unsqueeze(2),
        (4, 4, 4),
    )
    rt = Runtime(
        TestModels.decoder(architecture, 64), Mock(), torch.device("cpu")
    )
    runner = Parallel(rt, profiles, encoder, Mock(), portfolio)
    with (
        patch.object(Runtime, "encode") as encode,
        patch.object(Runtime, "decode", return_value=[" first ", " second "]),
    ):
        ids = torch.tensor([[3, 4, 1], [9, 4, 1]])
        encode.return_value = Tokens(
            ids, torch.ones_like(ids), torch.tensor([[True, True, False]] * 2)
        )
        runner = replace(
            runner,
            portfolio=replace(
                portfolio,
                options=tuple(
                    Option("stream", 0, float(i + 1)) for i in range(3)
                ),
            ),
        )
        result = runner.generate(prompts, 8)
    encode.assert_called_once_with(["held out", "another"])
    assert result.answers == [" first ", " second "]
    assert [x["target"] for x in result.traces] == ["sw", "ja"]
    assert result.tokens.size(0) == 2
