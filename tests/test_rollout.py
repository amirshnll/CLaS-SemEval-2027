from unittest.mock import Mock

import pytest
import torch

from steering.decoder import Tokens
from steering.rollout import Rollout
from tests.models import TestModels


@torch.inference_mode()
def test_preview_matches_greedy_tokens_without_mutating_the_live_cache() -> (
    None
):
    decoder = TestModels.decoder("llama", 64)
    assert decoder.model.generation_config is not None
    decoder.model.generation_config.eos_token_id = None
    ids = torch.tensor([[0, 0, 1, 2], [4, 2, 6, 3]])
    mask = ids.ne(0).long()
    batch = Tokens(ids, mask)
    reference = decoder.generate(batch, 7)
    preview = Rollout(decoder)
    assert preview.model is not decoder.model
    assert next(preview.model.parameters()) is next(decoder.model.parameters())
    output = decoder.model(
        input_ids=ids,
        attention_mask=mask,
        position_ids=(mask.cumsum(-1) - 1).clamp_min(0),
        use_cache=True,
    )
    cache = output.past_key_values
    before = [(k.clone(), v.clone()) for k, v in cache]
    callback = Mock(return_value=None)
    with decoder.layer(0).block.register_forward_hook(callback):
        projected = preview.extend(
            output.logits[:, -1].argmax(1), cache, mask, 7
        )
    callback.assert_not_called()
    assert torch.equal(projected, reference)
    assert cache.get_seq_length() == 4
    for (k, v), (x, y) in zip(cache, before, strict=True):
        assert torch.equal(k, x) and torch.equal(v, y)
    assert torch.equal(ids, batch.ids)
    with pytest.raises(ValueError):
        preview.extend(reference[:, 0], cache, mask[:, :-1], 4)
    assert preview.extend(reference[:, 0], cache, mask, 32).shape == (2, 32)
    for width in [1, 33]:
        with pytest.raises(ValueError):
            preview.extend(reference[:, 0], cache, mask, width)


def test_preview_rejects_unsupported_decoders_and_evicted_aya_prefixes() -> (
    None
):
    decoder = TestModels.decoder("cohere2", 32)
    decoder.model.config.sliding_window = 16
    preview = Rollout(decoder)
    preview.check_length(16)
    with pytest.raises(ValueError, match="window"):
        preview.check_length(17)
    decoder.model.config.model_type = "unrecognized"
    with pytest.raises(ValueError):
        Rollout(decoder)
