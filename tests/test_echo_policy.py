from dataclasses import replace
from unittest.mock import Mock, patch

import pytest
import torch

from steering.adaptive import Option
from steering.answer_model import Expectation
from steering.channels import Atlas
from steering.competition import Model
from steering.decoder import Precision, Runtime, Tokens
from steering.directions import PairDirections
from steering.echo_policy import EchoPolicy
from steering.echo_training import EchoBank
from steering.moments import Profiles
from steering.opening import Opening
from steering.parallel import Parallel
from steering.portfolio import Decision, Prompt
from steering.response_effect import Observation
from tests.models import TestModels


def example() -> tuple[Parallel, EchoPolicy]:
    torch.manual_seed(80)
    decoder = TestModels.decoder("llama", 64)
    assert decoder.model.generation_config is not None
    decoder.model.generation_config.eos_token_id = None
    runtime = Runtime(decoder, Mock(), torch.device("cpu"))
    states = torch.randn(3, 2, 16)
    rates = torch.zeros(3, 2, 32)
    rates[torch.arange(3), 0, torch.arange(3)] = 0.99
    profiles = Profiles(
        ("de", "sw", "fr"),
        states,
        rates,
        rates,
        states.unsqueeze(2),
        (400,) * 3,
    )
    portfolio = Mock(model=Model.LLAMA, options=[Option("stream", 0, 1.0)])
    portfolio.select.return_value = [
        Decision(portfolio.options[0], (1.0,))
    ] * 2
    predictor = Mock(model=Model.LLAMA, precision=Precision.FP16)
    predictor.predict.return_value = [Expectation(0.9, 0.9, 0.9, 0.1)] * 2
    encoder = Mock()
    encoder.encode.side_effect = lambda texts: torch.ones(len(texts), 4)
    detector = Mock()
    detector.identify.return_value = "sw"
    runner = Parallel(
        runtime,
        profiles,
        encoder,
        detector,
        portfolio,
        predictor,
        fluency=True,
        atlas=Atlas.rank(profiles, 1),
        boundary=True,
    )
    bank = EchoBank(
        torch.randn(2, 16),
        Precision.FP16,
        "sw",
        frozenset({Observation.fingerprint("seen")}),
        5,
        100,
    )
    return runner, EchoPolicy(bank, 0, 0.8)


def test_policy_targets_calibrated_rows_after_the_preview() -> None:
    runner, policy = example()
    directions = PairDirections(
        runner.runtime, runner.profiles, (("de", "sw"), ("de", "fr"))
    )
    assert policy.control(directions, 128) is None
    assert (
        policy.control(replace(directions, pairs=(("de", "fr"),)), 1024)
        is None
    )
    correction = policy.control(directions, 256)
    assert correction is not None
    assert correction.shift[0].any() and not correction.shift[1].any()
    assert abs(float(correction.shift[0] @ directions.difference(0)[0])) < 1e-5


def test_echo_bank_rejects_mismatched_bundles_and_training_prompts() -> None:
    runner, policy = example()
    with pytest.raises(ValueError):
        replace(runner, echo=policy, boundary=False)
    with pytest.raises(ValueError):
        replace(
            runner,
            echo=replace(
                policy, bank=replace(policy.bank, precision=Precision.BF16)
            ),
        )
    with pytest.raises(ValueError):
        replace(
            runner,
            echo=replace(
                policy, bank=replace(policy.bank, vectors=torch.ones(2, 8))
            ),
        )
    with pytest.raises(ValueError, match="overlap"):
        replace(runner, echo=policy).generate([Prompt("de", "sw", "seen")])


def test_mixed_decoding_preserves_opening_and_other_language() -> None:
    runner, policy = example()
    ids = torch.tensor([[3, 4, 1], [3, 4, 1]])
    batch = Tokens(
        ids, torch.ones_like(ids), torch.tensor([[True, True, False]] * 2)
    )
    prompts = [Prompt("de", "sw", "new"), Prompt("de", "fr", "new")]
    with (
        patch.object(Runtime, "encode", return_value=batch),
        patch.object(
            Runtime,
            "decode",
            side_effect=lambda t: ["One long sample"] * len(t),
        ),
        patch.object(
            Opening,
            "measure",
            return_value=[Opening(q.target, 0.9, 0.0, 0.0) for q in prompts],
        ),
    ):
        before = runner.generate(prompts, 150)
        after = replace(runner, echo=policy).generate(prompts, 150)
    assert torch.equal(before.tokens[:, :129], after.tokens[:, :129])
    assert torch.equal(before.tokens[1], after.tokens[1])
    assert (
        after.traces[0]["echo_layer"] == 0 and "echo_steps" in after.traces[0]
    )
    assert (
        "echo_steps" not in after.traces[1]
        and "echo_steps" not in before.traces[0]
    )
    assert not any(
        m._forward_hooks or m._forward_pre_hooks
        for m in runner.runtime.decoder.model.modules()
    )
