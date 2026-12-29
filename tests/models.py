from collections.abc import Callable
from typing import cast

from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    PretrainedConfig,
    PreTrainedModel,
)

from steering.decoder import Decoder


class TestModels:
    @staticmethod
    def decoder(
        architecture: str,
        vocabulary: int,
        width: int = 16,
        *,
        sliding: bool = False,
    ) -> Decoder:
        config = cast(Callable[..., PretrainedConfig], AutoConfig.for_model)
        build = cast(
            Callable[[PretrainedConfig], PreTrainedModel],
            AutoModelForCausalLM.from_config,
        )
        params: dict[str, object] = {
            "vocab_size": vocabulary,
            "hidden_size": width,
            "intermediate_size": 2 * width,
            "num_hidden_layers": 2,
            "num_attention_heads": width // 8,
            "num_key_value_heads": 2,
            "pad_token_id": 0,
            "eos_token_id": vocabulary - 1,
        }
        if architecture == "cohere2":
            params.update(
                head_dim=8,
                layer_types=[
                    "sliding_attention" if sliding else "full_attention",
                    "full_attention",
                ],
                sliding_window=32 if sliding else 4096,
            )
        return Decoder(build(config(architecture, **params)), 0)
