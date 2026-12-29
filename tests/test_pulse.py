import pytest
import torch
from torch import nn

from steering.decoder import Tokens
from steering.prefix import Prefix, PulseBatch


class TestPulse:
    def test_isolates_prompt_positions_and_respects_each_duration(
        self,
    ) -> None:
        block = nn.Identity()
        batch = Tokens(
            torch.ones(1, 4, dtype=torch.long),
            torch.ones(1, 4),
            torch.tensor([[False, True, True, False]]),
        )
        candidates = [
            Prefix(1, 1, torch.tensor([2.0, -2.0]), 0.5),
            Prefix(1, 2, torch.tensor([1.0, 1.0])),
        ]
        pulse = PulseBatch.expand(batch, candidates)
        assert len(pulse.tokens.ids) == 2
        original = torch.zeros(2, 4, 2)
        with pulse.apply(block):
            active = block(original)
            assert not active[:, 0].any()
            assert active[0, 1].tolist() == [1.0, -1.0]
            assert not active[1, 1].any()
            assert active[:, -1].tolist() == [[2.0, -2.0], [1.0, 1.0]]
            assert block(original[:, :1])[:, 0].tolist() == [
                [0.0, 0.0],
                [1.0, 1.0],
            ]
            assert not block(original[:, :1]).any()
        assert not original.any()
        assert not block(original).any()

    def test_cannot_inject_without_identifying_question_tokens(self) -> None:
        batch = Tokens(torch.ones(1, 1, dtype=torch.long), torch.ones(1, 1))
        with pytest.raises(ValueError, match="question"):
            PulseBatch.expand(batch, [Prefix(0, 1, torch.ones(2), 0.25)])

    def test_batched_search_cannot_confuse_layers(self) -> None:
        batch = Tokens(torch.ones(2, 1, dtype=torch.long), torch.ones(2, 1))
        with pytest.raises(ValueError, match="layer"):
            PulseBatch.expand(
                batch, [Prefix(i, 2, torch.ones(2)) for i in (0, 1)]
            )

    def test_offsets_ignore_the_template_and_left_padding(self) -> None:
        offsets = torch.tensor(
            [
                [[0, 0], [0, 2], [2, 5], [5, 7], [7, 10]],
                [[0, 0], [0, 0], [0, 1], [1, 4], [4, 6]],
            ]
        )
        mask = Tokens.question_mask(
            ["abXYZcdXYZ", "!foo??"], ["XYZ", "foo"], offsets
        )
        assert mask.tolist() == [
            [False, False, False, False, True],
            [False, False, False, True, False],
        ]
        with pytest.raises(ValueError):
            Tokens.question_mask(["abc"], ["xyz"], offsets[:1])

    def test_handles_whitespace_removed_by_the_chat_template(self) -> None:
        offsets = torch.tensor([[[0, 2], [2, 5], [5, 7]]])
        result = Tokens.question_mask(["##چرا!!"], ["  چرا\t"], offsets)
        assert result.tolist() == [[False, True, False]]
        with pytest.raises(ValueError):
            Tokens.question_mask(["##چرا!!"], ["  "], offsets)
