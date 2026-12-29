from contextlib import ExitStack
from unittest.mock import patch

import torch

from steering.adaptive import Option
from steering.answer_model import Expectation
from steering.directions import PairDirections
from steering.escape import Escape
from steering.parallel import FluentRecovery
from steering.recovery import Continuation
from steering.token_control import TokenControl
from tests.test_echo_recovery import example


def feedback() -> TokenControl:
    return TokenControl.build(
        [Expectation(0.9, 0.6, 0.8, 0.2), Expectation(0.6, 0.8, 0.9, 0.1)],
        torch.device("cpu"),
    )


@torch.inference_mode()
def test_mixed_layers_share_one_scale_per_token_without_sharing_feedback() -> (
    None
):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(19)
        pairs, batch, _ = example()
    decoder = pairs.runtime.decoder
    embedding = decoder.model.get_submodule("model.embed_tokens")
    policy = FluentRecovery(contrast=0, escape=0, min_matches=0)
    history = policy.history(2, torch.device("cpu"), set())
    reference = feedback()
    candidate = feedback()
    options = [Option("stream", i, 1.0) for i in range(2)]
    with patch.object(decoder.model.generation_config, "eos_token_id", None):
        with ExitStack() as stack:
            stack.enter_context(history.track(embedding))
            for i in range(2):
                updates = pairs.difference(i) * torch.eye(2)[i, :, None]
                stack.enter_context(
                    policy.stream(
                        decoder.layer(i).block,
                        history,
                        updates,
                        feedback=reference,
                    )
                )
            expected = decoder.generate(batch, 40)
        with (
            patch.object(FluentRecovery, "scale", wraps=policy.scale) as scale,
            patch.object(
                PairDirections,
                "gains",
                return_value={0: torch.ones(2), 1: torch.ones(2)},
            ),
        ):
            actual = policy.generate(
                pairs,
                batch,
                options[0],
                40,
                choices=options,
                feedback=candidate,
            )
    assert torch.equal(actual.tokens, expected)
    assert torch.equal(reference.total, candidate.total)
    assert torch.equal(reference.counts, candidate.counts)
    assert scale.call_count == expected.size(1)


@torch.inference_mode()
def test_forecast_branches_have_independent_scales_and_leave_no_hooks() -> (
    None
):
    pairs, batch, _ = example()
    decoder = pairs.runtime.decoder
    embedding = decoder.model.get_submodule("model.embed_tokens")
    policy = FluentRecovery()
    history = policy.history(2, torch.device("cpu"), {31})
    axis = pairs.difference(0)
    escape = Escape(0.7)
    with escape.attach(decoder.layer(0).block, history, axis) as state:
        continuation = Continuation(
            policy,
            {0: axis, 1: pairs.difference(1)},
            None,
            escape,
            axis,
            state,
        )
    with patch.object(FluentRecovery, "scale", wraps=policy.scale) as scale:
        for rows in (torch.tensor([0, 0]), torch.tensor([1, 1])):
            branch = history.fork(rows)
            with (
                branch.track(embedding),
                continuation.resume(decoder, branch, rows),
            ):
                decoder.logits(batch)
    assert scale.call_count == 2
    assert all(
        not m._forward_hooks and not m._forward_pre_hooks
        for m in decoder.model.modules()
    )
