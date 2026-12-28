from unittest.mock import Mock

import pytest
import torch

from steering.anticipation import Preview
from steering.lookahead import Lookahead
from steering.recurrence import Recurrence
from tests.models import TestModels


def test_distinct_scripts_use_the_last_residual_before_normalization() -> None:
    from steering.cues import TokenCues
    from steering.exit_control import ExitController, ExitPolicy
    from tests.test_exit_control import monitor

    decoder = TestModels.decoder("llama", 120)
    model = monitor().model
    cues = TokenCues.build(["日"] * 120, model.table[:, 0], "fa", "ja")
    audit = ExitController(
        model, ExitPolicy(high=0.4, preview=0.0, filtered=True), cues
    )
    assert audit.ahead is not None
    assert audit.ahead.layer(decoder) == decoder.depth - 1
    initial = ExitController(model, ExitPolicy(preview=0.0))
    assert initial.ahead is not None
    assert initial.ahead.layer(decoder) == decoder.depth - 2
    shared = TokenCues.build([" kwa"] * 120, model.table[:, 0], "de", "sw")
    latin = ExitController(model, audit.policy, shared)
    assert latin.ahead is not None
    assert latin.ahead.layer(decoder) == decoder.depth - 2
    h = Recurrence(1, torch.device("cpu"), {0})
    last = decoder.layer(decoder.depth - 1).block
    with audit.ahead.observe(decoder, h, torch.ones(16)):
        assert last._forward_hooks
        assert not decoder.model.get_submodule("lm_head")._forward_hooks
    assert not last._forward_hooks


def test_preview_is_causal_and_does_not_change_the_prompt_or_inactive_rows() -> None:
    block = torch.nn.Identity()
    history = Recurrence(3, torch.device("cpu"), {0})
    preview = Preview(torch.tensor([0.0, 1.0, -1.0, 0.0]), 0.5)
    lens = Lookahead(preview, 2.0)
    hidden = torch.tensor([[[0.0, 0.0, 12.0, 0.0]]] * 3)
    axis = torch.tensor([0.0, 1.0, 0.0, 0.0])
    read = Mock(return_value=hidden[:, 0])
    with lens.attach(block, history, axis, read):
        assert torch.equal(block(hidden), hidden)
        read.assert_not_called()
        for step in range(1, 9):
            history.observe(torch.tensor([1, 0, 2]))
            result = block(hidden)
        assert torch.equal(result[1:], hidden[1:])
        assert result[0, 0, 1] > 0 and result[0, 0, 1] <= 2
        assert torch.equal(result[:, :, [0, 2, 3]], hidden[:, :, [0, 2, 3]])
        for _ in range(5):
            history.observe(torch.tensor([1, 0, 2]))
            result = block(hidden)
        assert torch.equal(result, hidden)
    assert not block._forward_hooks
    a, b, c = lens.readings()
    assert [r["step"] for r in a] == [8]
    assert b == c == []
    assert a[0]["risk"] > 0.9 and a[0]["gain"] > 0
    assert hidden[0, 0, 1] == 0


@pytest.mark.parametrize("architecture", ["llama", "cohere2"])
def test_shadow_projection_never_changes_generation_in_audit_mode(
    architecture: str,
) -> None:
    decoder = TestModels.decoder(architecture, 32)
    table = torch.linspace(-1.0, 1.0, 32)
    lens = Lookahead(Preview(table, 0.5), 0.0)
    h = Recurrence(2, torch.device("cpu"), {0})
    block = decoder.layer(0).block
    ids = torch.tensor([[1, 2], [4, 5]])
    with torch.inference_mode():
        baseline = decoder.model(ids).logits
        for _ in range(8):
            h.observe(torch.tensor([30, 31]))
        with lens.observe(decoder, h, torch.ones(16)):
            x = torch.ones(2, 1, 16)
            assert lens.project(decoder, x[:, 0]).shape == (2, 32)
            norm = decoder.model.get_submodule("model.norm")
            head = decoder.model.get_submodule("lm_head")
            state = torch.randn_like(x)
            scale = float(getattr(decoder.model, "logit_scale", 1.0))
            native = head(norm(state))[:, 0] * scale
            assert torch.allclose(lens.project(decoder, state[:, 0]), native)
        from steering.decoder import Tokens

        batch = Tokens(ids, torch.ones_like(ids))
        expected = decoder.generate(batch, 18)
        with (
            h.track(decoder.model.get_submodule("model.embed_tokens")),
            lens.observe(decoder, h, torch.ones(16)),
        ):
            assert torch.equal(expected, decoder.generate(batch, 18))
        assert torch.equal(baseline, decoder.model(ids).logits)
    assert not block._forward_hooks
    assert len(lens.readings()) == 2
    with pytest.raises(ValueError):
        Lookahead(Preview(table, 0.4), float("nan"))
