import pytest
import torch

from steering.departure import ExitModel, Windows


def table() -> torch.Tensor:
    return torch.tensor([[0.0, 0.0], [-1.0, -0.8], [1.0, 0.8], [0.0, -1.0]])


def examples() -> Windows:
    rows = torch.tensor([[1] * 32, [2] * 32, [3] * 32] * 28)
    return Windows(
        rows,
        torch.tensor([1.0, 0.0, 1.0] * 28),
        torch.arange(28).repeat_interleave(3),
    )


def test_recent_prefix_distinguishes_language_signals() -> None:
    model = ExitModel.fit(table(), examples())
    prefixes = torch.tensor([[2] * 32, [1] * 32, [3] * 32, [2] * 24 + [1] * 8])
    prob = model.risk(prefixes)
    assert prob[0] < 0.1
    assert min(prob[1:3]) > 0.9
    assert prob[3] > prob[0]
    assert torch.allclose(
        model.risk(torch.cat((prefixes.flip(0), prefixes), 1)), prob
    )
    restored = ExitModel.read(model.export(), torch.device("cpu"))
    assert torch.allclose(restored.risk(prefixes), prob)
    assert torch.isfinite(restored.risk(torch.full((2, 32), -1))).all()


def test_equal_question_weight_prevents_a_long_failure_from_dominating() -> (
    None
):
    data = examples()
    duplicated = torch.cat((torch.arange(84), torch.arange(3).repeat(100)))
    extra = Windows(
        data.prefixes[duplicated],
        data.exits[duplicated],
        data.questions[duplicated],
    )
    x = ExitModel.fit(table(), data)
    y = ExitModel.fit(table(), extra)
    assert torch.allclose(
        x.risk(data.prefixes), y.risk(data.prefixes), atol=1e-5
    )


def test_prediction_rejects_unidentifiable_fits_and_corrupt_state() -> None:
    data = examples()
    for bad in (
        Windows(data.prefixes, data.exits, data.questions % 20),
        Windows(data.prefixes, torch.ones(84), data.questions),
        Windows(data.prefixes, data.exits[:20], data.questions),
    ):
        with pytest.raises(ValueError):
            ExitModel.fit(table(), bad)
    state = ExitModel.fit(table(), data).export()
    for change in (
        {"ids": [1, 1, 2]},
        {"ids": [-1, 2, 3]},
        {"weights": [0.0]},
        {"weights": [float("nan")] * 7},
    ):
        with pytest.raises(ValueError):
            ExitModel.read(state | change, torch.device("cpu"))


def test_window_indices_separate_the_future_and_exclude_short_suffixes() -> (
    None
):
    tokens = torch.arange(80)
    past, future = Windows.split(tokens)
    assert past.shape == (4, 32)
    assert past[0].tolist() == [-1] * 24 + list(range(8))
    assert future[0].tolist() == list(range(8, 56))
    assert past[-1].tolist() == list(range(32))
    assert future[-1].tolist() == list(range(32, 80))
    assert len(Windows.split(tokens[:55])[0]) == 0
    modified = tokens.clone()
    modified[8:] += 100
    assert torch.equal(Windows.split(modified)[0][0], past[0])
