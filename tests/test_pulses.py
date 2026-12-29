import pytest
import torch
from torch import nn

from steering.pulses import Intervention, LanguageSpace, Phases, Pulse


def space() -> LanguageSpace:
    return LanguageSpace(torch.eye(3), 0, 1)


def test_margin_keeps_the_source_separate_from_the_strongest_rival() -> None:
    scores = space().margins(
        torch.tensor([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
    )
    assert scores.tolist() == [[1, 1], [0, -1], [-1, 0]]
    with pytest.raises(ValueError):
        LanguageSpace(torch.eye(3), 0, 0)


def test_pulse_forks_one_window_and_records_independent_readings() -> None:
    block, later = nn.Identity(), nn.Identity()
    states = torch.tensor([[[1.0, 0.0, 0.0]]]).expand(3, 1, 3)
    policy = Pulse(3, 2, torch.tensor([1.0, 0.5, 1.5]))
    control = Intervention(space(), space(), torch.ones(3), policy)
    with control.attach(block, later):
        for step in range(9):
            edited = block(states)
            later(edited)
            expected = (
                torch.tensor([1.0, 0.5, 1.5])
                if step in (3, 4)
                else torch.ones(3)
            )
            assert torch.allclose(edited[:, 0, 1], expected / 2**0.5)
            if step == 3:
                snapshot = control.frames[3]
                assert snapshot.features[:, 0].tolist() == [-1.0] * 3
                assert snapshot.features[:, 3].tolist() == [1.0] * 3
                assert len(set(snapshot.after[:, 0].tolist())) == 3
                assert snapshot.downstream is not None
                assert torch.equal(snapshot.downstream, snapshot.after)
        assert control.frames[5].scale.tolist() == [1.0] * 3
    assert torch.equal(block(states), states)
    assert not later._forward_hooks


def test_ablation_separates_prefill_from_the_first_decode_step() -> None:
    block, later = nn.Identity(), nn.Identity()
    phases = Phases()
    control = Intervention(space(), space(), torch.ones(4), phases)
    x = torch.zeros(4, 3, 3)
    with control.attach(block, later):
        first = later(block(x))
        second = later(block(x[:, :1]))
        assert first[:, :, 1].ne(0).all(1).tolist() == [
            False,
            True,
            False,
            True,
        ]
        assert second[:, :, 1].ne(0).all(1).tolist() == [
            False,
            False,
            True,
            True,
        ]
    assert not block._forward_hooks


def test_exception_leaves_no_hooks_or_state_in_a_new_generation() -> None:
    a, b = nn.Identity(), nn.Identity()
    controller = Intervention(
        space(), space(), torch.ones(1), Pulse(0, 1, torch.tensor([0.5]))
    )
    with pytest.raises(ValueError), controller.attach(a, b):
        a(torch.ones(2, 1, 3))
    assert not a._forward_hooks and not b._forward_hooks
    with controller.attach(a, b):
        b(a(torch.ones(1, 2, 3)))
    assert list(controller.frames) == [0]
    with pytest.raises(ValueError):
        Pulse(2, 0, torch.ones(1))
    with pytest.raises(ValueError):
        Pulse(2, 3, torch.tensor([float("nan")]))
