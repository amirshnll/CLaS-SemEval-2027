import pytest
import torch

from steering.features import LanguageSpace, Protection


class TestLanguageSpace:
    def test_difference_is_normalized_and_reversible(self) -> None:
        space = LanguageSpace(torch.tensor([[0.0, 0.0], [3.0, 4.0]]))
        assert torch.allclose(space.direction(0, 1), torch.tensor([0.6, 0.8]))
        assert torch.equal(space.direction(1, 0), -space.direction(0, 1))

    def test_entropy_discards_silent_and_shared_neurons(self) -> None:
        rates = torch.tensor(
            [[0.9, 0.7, 0.0, 0.0], [0.9, 0.0, 0.0, 0.9], [0.9, 0.0, 0.0, 0.0]]
        )
        assert LanguageSpace(rates).specific(1, 2).tolist() == [3]
        assert LanguageSpace(rates).specific(2, 2).numel() == 0

    def test_equal_languages_do_not_produce_nan(self) -> None:
        assert not LanguageSpace(torch.ones(2, 3)).direction(0, 1).any()


class TestProtection:
    def test_dependent_contrasts_do_not_erase_other_dimensions(self) -> None:
        basis = Protection.fit(torch.tensor([[1.0, 0.0], [2.0, 0.0]]), 2)
        assert torch.allclose(
            basis.apply(torch.tensor([3.0, 4.0])),
            torch.tensor([0.0, 4.0]),
            atol=1e-5,
        )

    def test_empty_protection_is_identity(self) -> None:
        delta = torch.randn(3, 5)
        assert torch.equal(
            Protection.fit(torch.empty(0, 5), 0).apply(delta), delta
        )

    def test_negative_rank_is_invalid(self) -> None:
        with pytest.raises(ValueError):
            Protection.fit(torch.eye(2), -1)
