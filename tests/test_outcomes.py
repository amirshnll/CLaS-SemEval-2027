import torch

from steering.outcomes import Outcomes, Vocabulary


class TestVocabulary:
    def test_padding_and_shared_terms_do_not_count(self) -> None:
        source = torch.tensor([0, 1, 1, 1, 3])
        target = torch.tensor([0, 2, 2, 2, 3])
        words = Vocabulary.fit(source, target, 6, [0])
        assert words.evidence[[0, 3, 4]].tolist() == [0.0, 0.0, 0.0]
        assert words.evidence[1] < 0 < words.evidence[2]
        assert (
            words.expected(
                torch.tensor([[0.0, 2.0, 9.0, 0.0, 0.0, 0.0]])
            ).item()
            > 0
        )

    def test_single_foreign_word_does_not_count_as_persistent_drift(
        self,
    ) -> None:
        words = Vocabulary(torch.tensor([0.0, -1.0, 1.0]))
        examples = torch.tensor([[2, 2, 1, 2], [1, 1, 1, 1], [0, 0, 0, 0]])
        assert words.drift(examples).tolist() == [False, True, False]


class TestOutcomes:
    def test_language_gain_is_discounted_for_repetition_and_semantic_loss(
        self,
    ) -> None:
        score = Outcomes(
            Vocabulary(torch.tensor([0.0, -1.0, 1.0, 1.0, 1.0, 1.0])), 0
        )
        ids = torch.tensor(
            [[[1, 1, 1, 1], [2, 3, 4, 5], [2, 2, 2, 2], [2, 3, 4, 5]]]
        )
        meanings = torch.tensor(
            [[[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [0.0, 1.0]]]
        )
        gains = score.compare(ids, meanings, torch.zeros(1, 4))
        assert gains[0, 0] == 0
        assert gains[0, 1] > gains[0, 2] > 0
        assert gains[0, 1] > gains[0, 3]

    def test_empty_continuation_is_not_rewarded(self) -> None:
        score = Outcomes(Vocabulary(torch.tensor([0.0, -1.0, 1.0])), 0)
        ids = torch.tensor([[[1, 1, 1, 1], [0, 0, 0, 0]]])
        assert (
            score.compare(ids, torch.ones(1, 2, 4), torch.zeros(1, 2))[0, 1]
            < 0
        )
