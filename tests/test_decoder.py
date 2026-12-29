import pytest
import torch

from steering.decoder import Precision, Tokens
from steering.hooks import Edit, Recorder
from tests.models import TestModels


class TestDecoder:
    @pytest.mark.parametrize("architecture", ["llama", "cohere2"])
    def test_architecture_supports_tracing_and_greedy_pulses(
        self, architecture: str
    ) -> None:
        torch.manual_seed(7)
        engine = TestModels.decoder(architecture, 50, 32)

        layer = engine.layer(0)
        recorder = Recorder(layer)
        batch = Tokens(
            torch.tensor([[0, 1, 3], [1, 4, 6]]),
            torch.tensor([[0, 1, 1], [1, 1, 1]]),
        )
        with recorder.record():
            original = engine.logits(batch)
        assert recorder.sample.residual.shape == (2, 32)
        assert recorder.sample.neurons.shape == (2, 64)
        with Edit(layer.block, lambda x: -x).apply():
            assert not torch.equal(engine.logits(batch), original)
        assert torch.equal(engine.logits(batch), original)
        assert torch.equal(
            engine.generate(batch, 3)[:, 0], original.argmax(-1)
        )

    def test_prevents_native_bf16_on_volta(self) -> None:
        with pytest.raises(ValueError, match="BF16"):
            Precision.BF16.check(7)
        assert Precision.FP16.check(7) == torch.float16
        assert Precision.BF16.check(8) == torch.bfloat16

    def test_append_extends_mask_without_changing_original(self) -> None:
        x = Tokens(torch.tensor([[0, 5]]), torch.tensor([[0, 1]]))
        assert x.append(torch.tensor([[9, 3]])).mask.tolist() == [[0, 1, 1, 1]]
        assert x.mask.size(1) == 2
