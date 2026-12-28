from pathlib import Path
from unittest.mock import Mock, patch

import pytest
import torch

from steering.competition import Corpus, Model
from steering.decoder import Precision, Runtime
from steering.moments import Profiles
from steering.parallel import Parallel, Schedule
from steering.portfolio import Portfolio, Prompt
from tests.models import TestModels
from tests.test_portfolio import routes


def test_isolated_phrase_matches_leave_unflagged_steering_and_memory_unchanged() -> (
    None
):
    from steering.parallel import FluentRecovery
    from steering.recovery import Memory, Recovery

    policy = FluentRecovery()
    history = policy.history(2, torch.device("cpu"), set())
    history.monitor(torch.tensor([0.1, 0.8]))
    for token in [*range(1, 21), *range(1, 16), 42, 43, 44]:
        history.observe(torch.tensor([token, token]))
    original = Recovery(sustain=0.35).scale(history)
    adjusted = policy.scale(history)
    assert adjusted[0] == original[0] and adjusted[1] < original[1]
    memory = Memory(history, torch.tensor([1.0, 0.0]), 0.8, short_cycles=True)
    values = memory.correction(
        torch.tensor([[0.0, 10.0]] * 2), torch.tensor([[2.0, 1.0]] * 2)
    )
    assert torch.allclose(values[:, 1], torch.tensor([8.0, 0.8]))


def test_fluency_schedule_preserves_initial_steering_and_the_recovery_interval() -> (
    None
):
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
            assert policy.scale(history).tolist() == pytest.approx([0.035, 0.35])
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


def test_workload_preserves_order_for_different_question_counts(tmp_path: Path) -> None:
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
def test_parallel_run_reaches_the_real_decoder_with_per_row_targets_and_raw_outputs(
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
    rt = Runtime(TestModels.decoder(architecture, 64), Mock(), torch.device("cpu"))
    runner = Parallel(rt, profiles, encoder, Mock(), portfolio)
    with (
        patch.object(Runtime, "encode") as encode,
        patch.object(Runtime, "decode", return_value=[" first ", " second "]),
    ):
        from steering.decoder import Tokens

        ids = torch.tensor([[3, 4, 1], [9, 4, 1]])
        encode.return_value = Tokens(
            ids, torch.ones_like(ids), torch.tensor([[True, True, False]] * 2)
        )
        from dataclasses import replace

        from steering.adaptive import Option

        runner = replace(
            runner,
            portfolio=replace(
                portfolio,
                options=tuple(Option("stream", 0, float(i + 1)) for i in range(3)),
            ),
        )
        result = runner.generate(prompts, 8)
    encode.assert_called_once_with(["held out", "another"])
    assert result.answers == [" first ", " second "]
    assert [x["target"] for x in result.traces] == ["sw", "ja"]
    assert result.tokens.size(0) == 2
