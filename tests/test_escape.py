from unittest.mock import patch

import pytest
import torch

from steering.escape import Escape
from steering.recurrence import Recurrence


def test_lazy_escape_skips_idle_proposals_but_retains_the_same_history() -> (
    None
):
    history = Recurrence(2, torch.device("cpu"), set())
    axis = torch.tensor([1.0, 0.0])
    normal = Escape(0.5, min_matches=16)
    lazy = Escape(0.5, min_matches=16, lazy=True)
    left, right = torch.nn.Identity(), torch.nn.Identity()
    values = torch.tensor([[[7.0, 5.0]], [[4.0, 9.0]]])
    with normal.attach(left, history, axis), lazy.attach(right, history, axis):
        for i in range(125):
            history.observe(torch.tensor([i if i < 80 else 12, i]))
            expected = left(values)
            with patch.object(Escape, "adjust", wraps=lazy.adjust) as adjust:
                assert torch.equal(right(values), expected)
                if i < 80:
                    adjust.assert_not_called()
                if i == 124:
                    adjust.assert_called_once()
                    assert not torch.equal(expected, values)


def test_escape_removes_only_the_shared_component_and_caps_the_edit() -> None:
    axis = torch.tensor([1.0, 0.0, 0.0])
    values = torch.tensor([[4.0, 4.0, 3.0], [4.0, 4.0, 3.0], [4.0, 4.0, 3.0]])
    echo = torch.tensor(
        [[10.0, 20.0, 0.0], [10.0, -20.0, 0.0], [10.0, 0.0, 0.0]]
    )
    new = Escape(0.25).adjust(values, echo, axis)
    assert torch.equal(new[:, 0], values[:, 0])
    assert new[0, 1] == pytest.approx(2.75)
    assert new[0, 2] == 3
    assert torch.equal(new[1:], values[1:])
    for strength in [0.0, 1.1, float("nan")]:
        with pytest.raises(ValueError):
            Escape(strength)


def test_escape_only_affects_persistently_repetitive_rows() -> None:
    history = Recurrence(3, torch.device("cpu"), {0})
    block = torch.nn.Identity()
    policy = Escape(0.4)
    axis = torch.tensor([1.0, 0.0, 0.0])
    state = torch.tensor([[[7.0, 5.0, 0.0]]] * 3)
    with policy.attach(block, history, axis):
        block(torch.zeros_like(state))
        for i in range(1, 19):
            history.observe(torch.tensor([4, i, 0 if i == 17 else 5]))
            out = block(state)
            assert torch.equal(out[1:], state[1:])
            if i < 18:
                assert torch.equal(out, state)
        assert out[0, 0, 0] == 7
        assert out[0, 0, 1] < 5
        history.observe(torch.tensor([5, 19, 3]))
        assert torch.equal(block(state), state)
    assert not block._forward_hooks


def test_escape_setting_is_optional_and_bounded() -> None:
    from steering.recovery import Recovery

    assert Recovery().escape == 0
    assert Recovery(escape=0.35).escape == 0.35
    for level in (-0.01, 1.1, float("nan"), True):
        with pytest.raises(ValueError):
            Recovery(escape=level)


def test_contextual_escape_preserves_clean_and_brief_repeats() -> None:
    history = Recurrence(2, torch.device("cpu"), {0})
    block = torch.nn.Identity()
    axis = torch.tensor([1.0, 0.0, 0.0])
    anchor = torch.tensor([[[7.0, 0.0, 3.0]], [[4.0, 1.0, 5.0]]])
    repeated = anchor + torch.tensor([[[0.0, 6.0, 0.0]], [[0.0, 9.0, 0.0]]])
    with Escape(0.5, patience=24).attach(block, history, axis):
        block(anchor)
        for i in range(1, 33):
            history.observe(torch.tensor([i, i]))
            block(anchor)
        for i in range(1, 37):
            history.observe(torch.tensor([42, i + 100]))
            out = block(repeated)
            if i < 36:
                assert torch.equal(out, repeated)
        assert torch.equal(out[1], repeated[1])
        assert out[0].flatten().tolist() == pytest.approx([7.0, 3.0, 3.0])
        history.observe(torch.tensor([43, 144]))
        assert torch.equal(block(repeated), repeated)
    assert not block._forward_hooks


def test_a_long_loop_does_not_contaminate_the_reference_state() -> None:
    history = Recurrence(1, torch.device("cpu"), {0})
    block = torch.nn.Identity()
    base = torch.tensor([[[0.0, 4.0, 5.0]]])
    with Escape(0.7, patience=24).attach(
        block, history, torch.tensor([1.0, 0.0, 0.0])
    ):
        block(base)
        for i in range(250):
            history.observe(torch.tensor([1]))
            result = block(base + torch.tensor([3.0, 10.0, 0.0]))
        assert result.flatten().tolist() == pytest.approx([3.0, 7.0, 5.0])


def test_patience_requires_an_active_escape_and_a_full_repeat_window() -> None:
    from typing import cast

    from steering.recovery import Recovery

    assert Recovery().patience == 0
    assert Recovery(escape=0.5, patience=24).patience == 24
    with pytest.raises(ValueError):
        Recovery(patience=24)
    for level in (-1, 11, True, 128.5):
        with pytest.raises(ValueError):
            Escape(0.5, patience=cast(int, level))
        with pytest.raises(ValueError):
            Recovery(escape=0.5, patience=cast(int, level))


def test_density_counts_interrupted_repeats_and_expires_old_matches() -> None:
    history = Recurrence(2, torch.device("cpu"), {0})
    block = torch.nn.Identity()
    state = torch.tensor([[[7.0, 8.0]], [[5.0, 4.0]]])
    with Escape(0.5, min_matches=16).attach(
        block, history, torch.tensor([1.0, 0.0])
    ):
        block(state)
        for i in range(1, 65):
            history.observe(torch.tensor([i, i]))
            assert torch.equal(block(state), state)
        for i in range(20):
            history.observe(torch.tensor([90, 100 + i]))
            assert torch.equal(block(state), state)
        for i in range(20):
            history.observe(torch.tensor([91, 91]))
            changed = block(state)
            if i < 19:
                assert torch.equal(changed, state)
        assert changed[0, 0].tolist() == [7.0, 4.0]
        assert torch.equal(changed[1], state[1])
        for i in range(65):
            history.observe(torch.tensor([200 + i, 0]))
            assert torch.equal(block(state), state)
        for _ in range(20):
            history.observe(torch.tensor([99, 91]))
            assert torch.equal(block(state), state)


def test_density_waits_for_a_full_window_and_needs_active_recovery() -> None:
    from steering.recovery import Recovery

    with pytest.raises(ValueError):
        Recovery(min_matches=16)
    for level in (-1, 1, 65, True):
        with pytest.raises(ValueError):
            Recovery(escape=0.7, min_matches=level)
        with pytest.raises(ValueError):
            Escape(0.7, min_matches=level)
    history = Recurrence(1, torch.device("cpu"), {0})
    block = torch.nn.Identity()
    state = torch.tensor([[[2.0, 4.0]]])
    with Escape(0.5, min_matches=16).attach(
        block, history, torch.tensor([1.0, 0.0])
    ):
        for i in range(63):
            history.observe(torch.tensor([77]))
            assert torch.equal(block(state), state)
        history.observe(torch.tensor([77]))
        assert block(state)[0, 0].tolist() == [2.0, 2.0]
