from copy import deepcopy

import torch
from torch import Tensor
from transformers.cache_utils import DynamicCache

from steering.decoder import Decoder


class Rollout:
    def __init__(self, decoder: Decoder) -> None:
        original = decoder.model
        if original.config.model_type != "llama" or getattr(
            original.config, "sliding_window", None
        ):
            raise ValueError("The forecast requires full attention Llama")
        if any(m._forward_hooks or m._forward_pre_hooks for m in original.modules()):
            raise ValueError("Prepare the forecast before installing steering hooks")
        self.model = deepcopy(original, {id(p): p for p in original.parameters()})
        self.depth = decoder.depth

    @torch.inference_mode()
    def extend(
        self, first: Tensor, cache: DynamicCache, mask: Tensor, width: int
    ) -> Tensor:
        if (
            type(width) is not int
            or not 2 <= width <= 32
            or first.ndim != 1
            or first.dtype != torch.long
            or len(cache) != self.depth
            or mask.shape != (len(first), cache.get_seq_length())
        ):
            raise ValueError("Incompatible forecast prefix or horizon")
        branch = DynamicCache(ddp_cache_data=cache)
        positions = mask.long().sum(1, keepdim=True)
        predictions = [first]
        for offset in range(width - 1):
            mask = torch.cat((mask, torch.ones_like(mask[:, :1])), 1)
            result = self.model(
                input_ids=predictions[-1][:, None],
                attention_mask=mask,
                position_ids=positions + offset,
                past_key_values=branch,
                use_cache=True,
                logits_to_keep=1,
            )
            predictions.append(result.logits[:, -1].argmax(1))
        return torch.stack(predictions, 1)
