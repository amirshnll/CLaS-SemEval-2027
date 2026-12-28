import torch
from torch import nn

from steering.escape import Escape
from steering.recovery import Memory
from steering.recurrence import Recurrence


def test_forks_resume_from_the_same_prefix_and_never_advance_the_live_detector() -> (
    None
):
    history = Recurrence(2, torch.device("cpu"), {99}, early=True)
    for i in range(90):
        history.observe(torch.tensor([i % 3, i % 2 + 5]))
    rows = torch.tensor([1, 1, 0])
    other = history.fork(rows)
    assert other.events() == [history.events()[i] for i in rows]
    embedding = nn.Embedding(100, 4)
    with other.track(embedding, resume=True):
        embedding(torch.tensor([[5], [99], [0]]))
    assert other.step == 91
    assert other.active.tolist() == [True, False, True]
    assert other.lag.tolist() == [2, 0, 3]
    assert history.step == 90
    assert history.active.all()
    assert history.tokens[:, -1].tolist() == [2, 6]
    assert not embedding._forward_pre_hooks


def test_shadow_steering_carries_running_averages_and_echoes_across_the_split() -> None:
    history = Recurrence(2, torch.device("cpu"), {99})
    axis = torch.tensor([1.0, 0.0, 0.0])
    memory = Memory(history, axis, 0.35, True)
    escape = Escape(0.7, min_matches=16)
    lower, upper = nn.Identity(), nn.Identity()
    x = torch.tensor([[[2.0, 1.0, 0.0]], [[2.0, 3.0, 1.0]]])
    with memory.attach(lower) as m, escape.attach(upper, history, axis) as e:
        upper(lower(x))
        for i in range(72):
            history.observe(torch.tensor([i, 1]))
            upper(lower(x + i / 100))
        ids = torch.tensor([1, 1])
        branch = history.fork(ids)
        low, high = nn.Identity(), nn.Identity()
        switches = torch.tensor([False, True])
        with (
            Memory(branch, axis, 0.35, True).attach(low, m.fork(ids)),
            escape.attach(high, branch, axis, state=e.fork(ids), enabled=switches),
        ):
            for i in range(72, 81):
                branch.observe(torch.tensor([1, 1]))
                raw = low(x[ids] + i / 100)
                pair = high(raw)
                assert torch.equal(pair[0], raw[0])
                assert not torch.equal(pair[1], raw[1])
                assert history.step == i
                history.observe(torch.tensor([i, 1]))
                current = lower(x + i / 100)
                assert torch.allclose(raw[0], current[1])
                assert torch.allclose(pair[1], upper(current)[1])
    assert not low._forward_hooks and not high._forward_hooks
