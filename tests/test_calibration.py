import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from steering.calibration import Calibrator
from steering.decoder import Decoder, Tokens
from steering.discovery import Discovery
from steering.outcomes import Vocabulary
from steering.policy import Action


class TestCalibrator:
    def test_paired_rollouts_stay_finite_and_restore_model(self) -> None:
        torch.manual_seed(19)
        decoder = Decoder(
            LlamaForCausalLM(
                LlamaConfig(
                    vocab_size=25,
                    hidden_size=16,
                    intermediate_size=32,
                    num_hidden_layers=2,
                    num_attention_heads=2,
                    num_key_value_heads=2,
                    eos_token_id=24,
                    pad_token_id=0,
                )
            ),
            0,
        )
        source = Tokens(
            torch.tensor([[1, i, 4] for i in range(2, 8)]),
            torch.ones(6, 3, dtype=torch.long),
        )
        target = Tokens(source.ids + 9, source.mask)
        words = Vocabulary.fit(source.ids, target.ids, 25, [0, 24])
        discovery = Discovery(decoder, words).find(source, target, [0, 1])
        before = decoder.logits(source)
        trainer = Calibrator(decoder, words, discovery)
        calibration = trainer.fit([source], 4)
        assert calibration.rows >= 6
        assert torch.isfinite(calibration.plan.policy.gain).all()
        assert calibration.plan.index == discovery.index
        assert calibration.mean_gains["none"] == 0
        assert torch.equal(before, decoder.logits(source))
        with calibration.plan.intervene(decoder, Action.NONE) as controller:
            assert torch.equal(before, decoder.logits(source))
            assert controller.counts()["none"] == 6
        assert not decoder.layer(discovery.index).block._forward_hooks
        with pytest.raises(ValueError):
            trainer.fit([source], 1)

    def test_repeat_runs_each_action_for_each_prefix(self) -> None:
        batch = Tokens(torch.tensor([[1], [2]]), torch.ones(2, 1))
        expanded = Calibrator.branches(batch)
        assert expanded.ids.flatten().tolist() == [1] * len(Action) + [2] * len(Action)
        assert expanded.ids.shape == expanded.mask.shape
