import pytest
import torch

from steering.answer_model import Expectation
from steering.recovery import Recovery
from steering.recurrence import Recurrence
from steering.token_control import TokenControl


def test_token_feedback_relaxes_aligned_tokens_restores_drift_and_respects_release() -> (
    None
):
    h = Recurrence(3, torch.device("cpu"), set())
    feedback = TokenControl.build(
        [Expectation(0.9, 0.6, 0.7, 0.5)] * 3, torch.device("cpu")
    )
    delta = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 0.0]])
    states = torch.tensor([[[8.0, 1.0]], [[-8.0, 1.0]], [[4.0, 1.0]]])
    block = torch.nn.Identity()
    with Recovery(sustain=0.5).stream(block, h, delta, feedback=feedback):
        assert torch.equal(block(states), states + delta[:, None])
        for token in range(25):
            h.observe(torch.tensor([token] * 3))
        new = block(states) - states
        assert 0.25 < new[0, 0, 0] < 0.5 < new[1, 0, 0] < 0.7
        assert not new[2].any()
        assert not new[:, :, 1].any()
        h.active[1] = False
        h.last[0] = h.step
        assert torch.equal(block(states), states)
    assert not block._forward_hooks
    assert feedback.counts.tolist() == [1, 1, 0]


def test_shadow_feedback_copies_risk_without_updating_live_telemetry() -> None:
    low = Expectation(0.95, 0.95, 0.98, 0.05)
    high = Expectation(0.6, 0.25, 0.5, 0.75)
    policy = TokenControl.build([low, high], torch.device("cpu"))
    fork = policy.fork(torch.tensor([1, 1, 0, 0]))
    history = Recurrence(4, torch.device("cpu"), set())
    history.step = 90
    states = torch.tensor([[[2.0, 1.0]]] * 4)
    factors = fork.adjust(
        history, states, torch.tensor([[1.0, 0.0]] * 4), torch.ones(4)
    )
    assert factors[0] == factors[1] < factors[2] == factors[3]
    assert not policy.counts.any()
    with pytest.raises(ValueError):
        policy.adjust(history, states, torch.ones((4, 2)), torch.ones(4))


def test_taper_only_eases_aligned_late_tokens_on_selected_rows_and_their_forks() -> (
    None
):
    device = torch.device("cpu")
    estimates = [Expectation(0.9, 0.8, 0.8, 0.2)] * 3
    with pytest.raises(ValueError):
        TokenControl.build(estimates, device, taper=[True])
    control = TokenControl.build(estimates, device, taper=[True, False, True])
    baseline = TokenControl.build(estimates, device)
    history = Recurrence(3, device, set())
    states = torch.tensor([[[1.0, 0.0]], [[1.0, 0.0]], [[-1.0, 0.0]]])
    direction = torch.tensor([[1.0, 0.0]] * 3)
    scale = torch.ones(3)
    history.step = 32
    original = baseline.adjust(history, states, direction, scale)
    assert torch.equal(control.adjust(history, states, direction, scale), original)
    history.step = 160
    eased = control.adjust(history, states, direction, scale)
    assert 0 < eased[0] < original[0] / 2
    assert torch.equal(eased[1:], original[1:])
    rows = torch.tensor([1, 0, 0])
    forecast = control.fork(rows).adjust(
        history.fork(rows), states[rows], direction, scale
    )
    assert torch.equal(forecast, eased[rows])
    assert control.counts.tolist() == [2, 2, 2]
