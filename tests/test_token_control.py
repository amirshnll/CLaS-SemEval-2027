import pytest
import torch

from steering.answer_model import Expectation
from steering.recovery import Recovery
from steering.recurrence import Recurrence
from steering.token_control import Envelope, TokenControl


def test_token_feedback_eases_alignment_and_corrects_drift_until_release() -> (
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


def test_taper_only_eases_late_aligned_tokens_in_selected_rows_and_forks() -> (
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
    assert torch.equal(
        control.adjust(history, states, direction, scale), original
    )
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


def test_opening_and_sustained_steering_are_independent_per_response() -> None:
    device = torch.device("cpu")
    prior = [Expectation(0.9, 0.6, 0.7, 0.4)] * 2
    loop = TokenControl.build(
        prior, device, envelopes=[Envelope(1.4, 1.2, 0.2), Envelope()]
    )
    base = TokenControl.build(prior, device)
    history = Recurrence(2, device, set())
    delta = torch.ones(2, 3)
    x = torch.zeros(2, 1, 3)
    for step, factor in [
        (0, 1.4),
        (1, 1.2),
        (8, 1.2),
        (16, 0.7),
        (24, 0.2),
        (120, 0.2),
    ]:
        history.step = step
        original = base.adjust(history, x, delta, torch.ones(2))
        adjusted = loop.adjust(history, x, delta, torch.ones(2))
        assert adjusted.tolist() == pytest.approx([factor, 1.0])
        assert torch.equal(adjusted[1:], original[1:])
        rows = torch.tensor([1, 0, 0])
        branch = loop.fork(rows)
        assert torch.equal(
            branch.adjust(
                history.fork(rows), x[rows], delta[rows], torch.ones(3)
            ),
            adjusted[rows],
        )
    assert loop.counts.tolist() == [3, 3]
    assert not loop.adjust(history, x, delta, torch.zeros(2)).any()
    history.active[0] = False
    history.step = 4
    assert loop.adjust(history, x, delta, torch.ones(2)).tolist() == [0.0, 1.0]


def test_opening_schedule_rejects_misaligned_or_unsafe_strengths() -> None:
    for weight in [-0.1, 2.1, float("nan"), float("inf")]:
        with pytest.raises(ValueError):
            Envelope(1.0, weight, 0.6)
    with pytest.raises(ValueError):
        TokenControl.build(
            [Expectation(1, 1, 1, 0)], torch.device("cpu"), envelopes=[]
        )


def test_prompt_scaling_separates_context_from_assistant_boundary() -> None:
    history = Recurrence(3, torch.device("cpu"), set())
    estimates = [Expectation(1, 1, 1, 0)] * 3
    content = torch.tensor(
        [
            [False, True, True, False, False],
            [True, True, False, False, False],
            [False, False, True, True, False],
        ]
    )
    schedules = [
        Envelope(1.5, 0.5, 0.5, context=0.0),
        Envelope(context=0.5),
        Envelope(),
    ]
    control = TokenControl.build(
        estimates, content.device, envelopes=schedules, content=content
    )
    block = torch.nn.Identity()
    update = torch.tensor([[1.0, 0.0]] * 3)
    with Recovery().stream(block, history, update, feedback=control):
        x = torch.zeros((3, 5, 2))
        y = block(x)
        assert y[:, :, 0].tolist() == [
            [0, 0, 0, 1.5, 1.5],
            [0.5, 0.5, 1, 1, 1],
            [1, 1, 1, 1, 1],
        ]
        assert not y[:, :, 1].any() and not x.any()
        history.observe(torch.tensor([1, 2, 3]))
        assert block(x[:, :1])[:, 0, 0].tolist() == [0.5, 1, 1]
    with pytest.raises(ValueError):
        TokenControl.build(estimates, content.device, envelopes=schedules)
    with pytest.raises(ValueError):
        TokenControl.build(
            estimates, content.device, envelopes=schedules, content=content[:2]
        )
    with pytest.raises(ValueError):
        TokenControl.build(
            estimates,
            content.device,
            envelopes=schedules,
            content=torch.zeros_like(content),
        )
