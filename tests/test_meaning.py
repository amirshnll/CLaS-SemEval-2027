import pytest
import torch

from steering.meaning import Anchors, Encoder, Fidelity


class TestFidelity:
    def test_digits_are_normalized_and_replacements_penalized(self) -> None:
        assert Fidelity.number_loss("There are 21", "۲۱ عدد") == 0
        assert Fidelity.number_loss("15 in 2024", "۵۰ در ۲۰۲۴") == 0.5
        assert Fidelity.number_loss("15", "50") == 1
        assert Fidelity.number_loss("No digits", "پاسخ") == 0

    def test_repetition_does_not_depend_on_whitespace(self) -> None:
        assert Fidelity.repetition("東京都は日本の首都です。" * 20) > 0.8
        assert Fidelity.repetition("Yes.") == 0

    def test_match_beats_unrelated_and_empty_content(self) -> None:
        refs = ["first", "second"]
        bank = Anchors(refs, torch.eye(2))
        outputs = ["related", "unrelated", "", "correct"]
        embeddings = torch.tensor(
            [[1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [0.0, 1.0]]
        )
        scores = bank.compare(outputs, embeddings)
        assert scores[0].margin > 0 > scores[1].margin
        assert scores[0].value > scores[1].value
        assert scores[2].value == 0
        assert scores[3].value == pytest.approx(1)
        with pytest.raises(ValueError):
            bank.compare(outputs[:-1], embeddings[:-1])

    def test_padding_is_excluded_from_pooling(self) -> None:
        hidden = torch.tensor([[[1.0, 0.0], [1.0, 0.0], [0.0, 10.0]]])
        pooled = Encoder.pool(hidden, torch.tensor([[1, 1, 0]]))
        assert torch.allclose(pooled, torch.tensor([[1.0, 0.0]]))

    def test_aggregation_uses_every_chunk_and_preserves_input_order(
        self,
    ) -> None:
        parts = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
        result = Encoder.combine(parts, [0, 0, 1], [3, 1, 1])
        assert torch.allclose(result[0], torch.tensor([3.0, 1.0]) / 10**0.5)
        assert torch.equal(result[1], torch.tensor([0.0, 1.0]))
