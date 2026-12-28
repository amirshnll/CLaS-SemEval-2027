from unittest.mock import patch

import pytest
import torch

from steering.anticipation import Preview
from steering.cues import TokenCues
from steering.decoder import Tokens
from steering.horizon import Horizon, Watch
from steering.recurrence import Recurrence
from steering.rollout import Rollout
from tests.models import TestModels


def cue_table(size: int = 5) -> Preview:
    values = torch.ones(size)
    values[:5] = torch.tensor([0.0, 1.0, -1.0, 0.0, -1.0])
    cues = TokenCues(values, values < 0, False)
    return Preview(values, 0.4, cues)


def test_distinguish_japanese_prose_from_numeric_units_and_inline_translations() -> (
    None
):
    tokens = ["", "時", "ب", "です", "ف", " (", "（", " ", "車"]
    cues = TokenCues.build(tokens, torch.zeros(len(tokens)), "fa", "ja")
    history = Recurrence(5, torch.device("cpu"), {0})
    for _ in range(8):
        history.observe(torch.tensor([3, 3, 3, 1, 3]))
    watch = Watch(Preview(cues.history, 0.4, cues), history, 0.0)
    watch.issue(
        history,
        torch.tensor(
            [
                [8, 7, 2, 4, 4, 4, 7, 7],
                [8, 5, 2, 4, 4, 4, 7, 7],
                [8, 6, 2, 4, 4, 4, 7, 7],
                [1, 7, 2, 4, 4, 4, 7, 7],
                [8, 5, 7, 2, 4, 4, 4, 7],
            ]
        ),
    )
    assert [len(row) for row in watch.readings()] == [1, 0, 0, 0, 0]


def test_a_shared_script_pair_does_not_require_japanese_text() -> None:
    tokens = ["", " habari", " später", " ", " machen", " ("]
    cues = TokenCues.build(
        tokens, torch.tensor([0.0, 1.0, -1.0, 0.0, -1.0, 0.0]), "de", "sw"
    )
    history = Recurrence(2, torch.device("cpu"), {0})
    for _ in range(8):
        history.observe(torch.ones(2, dtype=torch.long))
    watch = Watch(Preview(cues.history, 0.4, cues), history, 0.0)
    watch.issue(
        history, torch.tensor([[1, 3, 2, 4, 3, 3, 1, 1], [1, 5, 2, 4, 3, 3, 1, 1]])
    )
    assert [len(row) for row in watch.readings()] == [1, 0]


def test_only_warn_about_sustained_future_switches_in_established_responses() -> None:
    h = Recurrence(9, torch.device("cpu"), {0})
    for i in range(8):
        h.observe(torch.tensor([1, 1, 1, 1, 1, 0, 2, 1, 1]))
    watch = Watch(cue_table(), h, 8.0)
    paths = torch.tensor(
        [
            [1, 3, 2, 4, 4, 4, 3, 1],
            [2, 2, 2, 2, 2, 2, 2, 2],
            [1, 3, 2, 3, 1, 1, 1, 1],
            [1, 3, 0, 2, 2, 2, 2, 2],
            [1, 3, 2, 0, 2, 2, 2, 2],
            [1, 3, 2, 4, 4, 4, 3, 1],
            [1, 3, 2, 4, 4, 4, 3, 1],
            [1, 1, 1, 1, 2, 4, 4, 2],
            [1, 1, 1, 1, 1, 2, 4, 4],
        ]
    )
    watch.issue(h, paths)
    assert [[r["lead"] for r in row] for row in watch.readings()] == [
        [3],
        [],
        [],
        [],
        [],
        [],
        [],
        [5],
        [],
    ]
    assert watch.readings()[0][0]["step"] == 8


def test_intervene_only_at_the_predicted_onset_after_matching_the_prefix_and_live_risk() -> (
    None
):
    h = Recurrence(5, torch.device("cpu"), {0})
    for _ in range(8):
        h.observe(torch.ones(5, dtype=torch.long))
    watch = Watch(cue_table(), h, 8.0)
    watch.issue(h, torch.tensor([[1, 3, 2, 2, 4, 1, 1, 1]] * 5))
    scores = torch.tensor([[0.0, 0.0, 15.0, 0.0, 0.0]] * 5)
    h.observe(torch.tensor([1, 3, 1, 0, 1]))
    assert not watch.confirm(h, scores).any()
    h.observe(torch.tensor([3, 3, 3, 3, 3]))
    scores[2, 1] = 30.0
    h.last[-1] = h.step
    gain = watch.confirm(h, scores)
    assert gain[0].item() == pytest.approx(8.0, abs=0.001)
    assert not gain[1:].any()
    first = watch.readings()[0][0]
    assert first["step"] == 8 and first["lead"] == 3 and first["gain"] == gain[0].item()
    assert all(row[0]["gain"] == 0 for row in watch.readings()[1:])
    h.observe(torch.ones(5, dtype=torch.long))
    assert not watch.confirm(h, scores).any()


@torch.inference_mode()
def test_horizon_uses_live_cached_prefixes_without_changing_the_answer() -> None:
    decoder = TestModels.decoder("llama", 64)
    assert decoder.model.generation_config is not None
    decoder.model.generation_config.eos_token_id = None
    ids = torch.tensor([[0, 1, 2], [5, 4, 6]])
    batch = Tokens(ids, ids.ne(0).long())
    reference = decoder.generate(batch, 18)
    branch = Rollout(decoder)
    h = Recurrence(2, torch.device("cpu"), set())
    preview = cue_table(64)
    lens = Horizon(preview, 0.0, branch, batch.mask, 8)
    block = decoder.layer(decoder.depth - 1).block
    with (
        patch.object(branch, "extend", wraps=branch.extend) as extend,
        h.track(decoder.model.get_submodule("model.embed_tokens")),
        lens.observe(decoder, h, torch.ones(16)),
    ):
        observed = decoder.generate(batch, 18)
        assert extend.call_count == 3
        for step, call in zip((8, 12, 16), extend.call_args_list, strict=True):
            first, _, mask, width = call.args
            assert torch.equal(first, reference[:, step])
            assert torch.equal(mask, batch.append(reference[:, :step]).mask)
            assert width == 8
    assert torch.equal(reference, observed)
    assert h.step == 17
    assert len(lens.readings()) == 2
    assert not block._forward_hooks
    for width in (5, 17):
        with pytest.raises(ValueError):
            Horizon(preview, 0.0, branch, batch.mask, width)
