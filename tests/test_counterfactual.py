from collections.abc import Iterator
from contextlib import contextmanager

import pytest
import torch
from torch import Tensor, nn

from steering.counterfactual import Forecast, PairedRollout, Trajectory
from steering.decoder import Decoder, Tokens
from steering.recurrence import Recurrence
from tests.models import TestModels


@pytest.mark.parametrize("architecture", ["llama", "cohere2"])
@torch.inference_mode()
def test_both_futures_match_separate_greedy_runs_with_left_padding(
    architecture: str,
) -> None:
    torch.manual_seed(321)
    decoder = TestModels.decoder(
        architecture, 64, sliding=architecture == "cohere2"
    )
    assert decoder.model.generation_config is not None
    decoder.model.generation_config.eos_token_id = None
    ids = torch.tensor([[0, 0, 1, 2], [4, 2, 6, 3], [0, 3, 5, 6]])
    tokens = Tokens(ids, ids.ne(0).long())
    original = decoder.generate(tokens, 9)
    layer = decoder.layer(0).block
    embedding = decoder.model.get_submodule("model.embed_tokens")
    history = Recurrence(3, ids.device, set())
    selected = torch.tensor([True, False, True])

    def invert(
        module: nn.Module, inputs: tuple[Tensor, ...], x: Tensor
    ) -> Tensor:
        return -x if history.step == 2 else x

    with history.track(embedding), layer.register_forward_hook(invert):
        modified = decoder.generate(tokens, 9)
    assert not torch.equal(original[selected, 2:], modified[selected, 2:])
    preview = PairedRollout(decoder, 0, tokens.mask)
    predictions: list[Forecast] = []

    def inspect(
        module: nn.Module, inputs: tuple[Tensor, ...], x: Tensor
    ) -> None:
        if history.step == 2:
            projections = preview.predict(
                history, selected, x[:, 0], -x[:, 0], 7
            )
            predictions.extend(projections)
            assert history.step == 2

    with (
        preview.capture(),
        history.track(embedding),
        layer.register_forward_hook(inspect),
    ):
        result = decoder.generate(tokens, 9)
    assert torch.equal(result, original)
    assert [list(p.control.tokens) for p in predictions] == original[
        selected, 2:
    ].tolist()
    assert [list(p.treatment.tokens) for p in predictions] == modified[
        selected, 2:
    ].tolist()
    assert not layer._forward_pre_hooks and not layer._forward_hooks
    with pytest.raises(ValueError):
        preview.predict(
            history, selected, torch.ones((3, 16)), torch.zeros((3, 16)), 7
        )


def test_compare_visible_repetitions_without_rewarding_early_termination() -> (
    None
):
    before = Trajectory.read([3, 3, 3, 3], [1, 1, 1, 1], {99})
    after = Trajectory.read([3, 4, 5, 6], [1, 0, 0, 0], {99})
    end = Trajectory.read([3, 99, 4, 5], [1, 0, 2, 2], {99})
    assert end.tokens == (3, 99) and end.matches == 1
    assert Forecast(before, after).improves
    assert not Forecast(before, before).improves
    assert not Forecast(before, end).improves
    assert not Forecast(after, before).improves


@torch.inference_mode()
def test_failed_forecast_releases_hooks_and_preserves_prefix() -> None:
    decoder = TestModels.decoder("llama", 64)
    assert decoder.model.generation_config is not None
    decoder.model.generation_config.eos_token_id = None
    ids = torch.tensor([[5, 3]])
    mask = torch.ones_like(ids)
    history = Recurrence(1, ids.device, set())
    preview = PairedRollout(decoder, 0, mask)
    layer = decoder.layer(0).block

    @contextmanager
    def fail(
        branch: Decoder, state: Recurrence, rows: Tensor
    ) -> Iterator[None]:
        assert state.step == 1 and rows.tolist() == [0, 0]
        with branch.layer(0).block.register_forward_hook(lambda m, args, x: x):
            yield
            raise RuntimeError("interrupted")

    def inspect(
        module: nn.Module, inputs: tuple[Tensor, ...], x: Tensor
    ) -> None:
        if history.step == 1:
            preview.predict(
                history, history.active, x[:, 0], -x[:, 0], 4, fail
            )

    with (
        pytest.raises(RuntimeError, match="interrupted"),
        preview.capture(),
        history.track(decoder.model.get_submodule("model.embed_tokens")),
        layer.register_forward_hook(inspect),
    ):
        decoder.generate(Tokens(ids, mask), 5)
    assert history.step == 1
    for model in [decoder.model, preview.shadow.model]:
        assert all(
            not m._forward_pre_hooks and not m._forward_hooks
            for m in model.modules()
        )
