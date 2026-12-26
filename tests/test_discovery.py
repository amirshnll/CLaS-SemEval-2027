import torch
from transformers import LlamaConfig, LlamaForCausalLM

from steering.decoder import Decoder, Tokens
from steering.discovery import Components, Discovery
from steering.hooks import Sample
from steering.outcomes import Vocabulary


def batch(ids: list[list[int]]) -> Tokens:
    values = torch.tensor(ids)
    return Tokens(values, torch.ones_like(values))


class TestComponents:
    def test_selects_entire_head_and_distinct_neurons(self) -> None:
        zeros = torch.zeros(3, 4)
        donor = torch.tensor([[0.0, 0.0, 4.0, 3.0]]).repeat(3, 1)
        source = Sample(torch.tensor([[0.0, 1.0, 0.0, 0.0]]).repeat(3, 1), zeros, zeros)
        target = Sample(donor, donor, donor)
        selected = Components.select(source, target, 2, 1)
        assert selected.head.tolist() == [2, 3]
        assert selected.neurons.tolist() == [2, 1]

    def test_rejects_misaligned_pairs(self) -> None:
        from pytest import raises

        with raises(ValueError):
            Discovery(self.model(), Vocabulary(torch.zeros(20))).find(
                batch([[1, 2]]), batch([[3, 4], [5, 6]]), [0]
            )

    @staticmethod
    def model() -> Decoder:
        torch.manual_seed(41)
        return Decoder(
            LlamaForCausalLM(
                LlamaConfig(
                    vocab_size=20,
                    hidden_size=16,
                    intermediate_size=32,
                    num_hidden_layers=2,
                    num_attention_heads=2,
                    num_key_value_heads=2,
                )
            ),
            0,
        )

    def test_patches_and_traces_real_decoder_without_leaking_hooks(self) -> None:
        decoder = self.model()
        vocab = Vocabulary(torch.linspace(-1.0, 1.0, 20))
        x = batch([[1, 2], [4, 2], [3, 2], [6, 2]])
        y = batch([[1, 8], [4, 8], [3, 8], [6, 8]])
        before = decoder.logits(x)
        result = Discovery(decoder, vocab).find(x, y, [0, 1], (x, y))
        assert len(result.evidence) == 2
        assert result.index in (0, 1)
        assert result.evidence[result.index].layer == result.index
        assert result.protection.basis.size(0) > 0
        assert torch.isfinite(result.alternatives.vectors).all()
        assert torch.equal(before, decoder.logits(x))
        assert not decoder.layer(1).block._forward_hooks
