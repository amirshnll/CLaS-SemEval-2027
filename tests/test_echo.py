import pytest
import torch

from steering.echo import EchoPairs


def test_repeated_continuations_are_paired_at_the_same_preceding_token() -> (
    None
):
    pairs = EchoPairs.match([3, 10, 11, 12, 4, 3, 10, 11, 12, 5], width=3)
    assert pairs.original == (0,)
    assert pairs.repeated == (5,)
    assert pairs.mass == 1
    assert (
        EchoPairs.match([3, 10, 11, 12, 4, 9, 10, 11, 12], width=3).mass == 0
    )


def test_multiple_repetitions_do_not_shift_the_reference_into_the_loop() -> (
    None
):
    pairs = EchoPairs.match(
        [1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 7, 1, 2, 3, 4], width=3
    )
    assert pairs.original == (0, 0)
    assert pairs.repeated == (6, 11)
    assert EchoPairs.match([1, 1, 1, 1, 1], width=3).mass == 0


def test_per_answer_contrast_ignores_padding_and_preserves_shape() -> None:
    samples = [EchoPairs((0, 0), (3, 6)), EchoPairs((1,), (5,))]
    weights = EchoPairs.weights(samples, [2, 3], 10, torch.device("cpu"))
    states = torch.zeros(2, 10, 2, dtype=torch.float16)
    states[0, 2] = torch.tensor([6, 3])
    states[0, 5] = torch.tensor([1, 0])
    states[0, 8] = torch.tensor([3, 2])
    states[1, 4] = torch.tensor([2, 5])
    states[1, 8] = torch.tensor([4, 1])
    states[:, 0] = 100
    before = states.clone()
    assert torch.equal(
        EchoPairs.reduce(states, weights),
        torch.tensor([[4.0, 2.0], [-2.0, 4.0]]),
    )
    assert torch.equal(states, before)
    assert torch.equal(weights.sum(1), torch.zeros(2))


def test_invalid_spans_and_missing_contrasts_are_rejected() -> None:
    with pytest.raises(ValueError):
        EchoPairs.match([2, 3], width=1)
    for pair, offset in [
        (EchoPairs((), ()), 1),
        (EchoPairs((1,), (4,)), 4),
        (EchoPairs((1,), (4,)), -1),
    ]:
        with pytest.raises(ValueError):
            EchoPairs.weights([pair], [offset], 8, torch.device("cpu"))
    with pytest.raises(ValueError):
        EchoPairs.reduce(torch.zeros(2, 4, 3), torch.ones(2, 5))
