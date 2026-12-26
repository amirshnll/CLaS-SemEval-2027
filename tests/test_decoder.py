import pytest
import torch
from transformers import (
    LlamaForCausalLM,
    LlamaConfig,
    Cohere2Config,
    Cohere2ForCausalLM,
)
from steering.decoder import Decoder, Precision, Tokens
from steering.hooks import Recorder, Edit


class TestDecoder:
    @pytest.mark.parametrize("architecture", ["llama", "cohere2"])
    def test_architecture_supports_tracing_and_greedy_pulses(
        self, architecture: str
    ) -> None:
        torch.manual_seed(7)
        if architecture == "llama":
            model = LlamaForCausalLM(
                LlamaConfig(
                    vocab_size=50,
                    hidden_size=32,
                    intermediate_size=64,
                    num_hidden_layers=2,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    pad_token_id=0,
                    eos_token_id=49,
                )
            )
        else:
            model = Cohere2ForCausalLM(
                Cohere2Config(
                    vocab_size=50,
                    hidden_size=32,
                    intermediate_size=64,
                    num_hidden_layers=2,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    head_dim=8,
                    pad_token_id=0,
                    eos_token_id=49,
                    layer_types=["full_attention", "full_attention"],
                )
            )
        engine = Decoder(model.eval(), 0)
        layer = engine.layer(0)
        recorder = Recorder(layer)
        batch = Tokens(
            torch.tensor([[0, 1, 3], [1, 4, 6]]), torch.tensor([[0, 1, 1], [1, 1, 1]])
        )
        with recorder.record():
            original = engine.logits(batch)
        assert recorder.sample.residual.shape == (2, 32)
        assert recorder.sample.neurons.shape == (2, 64)
        with Edit(layer.block, lambda x: -x).apply():
            assert not torch.equal(engine.logits(batch), original)
        assert torch.equal(engine.logits(batch), original)
        assert torch.equal(engine.generate(batch, 3)[:, 0], original.argmax(-1))

    def test_prevents_native_bf16_on_volta(self) -> None:
        with pytest.raises(ValueError, match="BF16"):
            Precision.BF16.check(7)
        assert Precision.FP16.check(7) == torch.float16
        assert Precision.BF16.check(8) == torch.bfloat16

    def test_append_extends_mask_without_changing_original(self) -> None:
        x = Tokens(torch.tensor([[0, 5]]), torch.tensor([[0, 1]]))
        assert x.append(torch.tensor([[9, 3]])).mask.tolist() == [[0, 1, 1, 1]]
        assert x.mask.size(1) == 2
