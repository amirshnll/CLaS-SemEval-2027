import pytest
import torch

from steering.escape import Escape
from steering.recurrence import Recurrence


def test_escape_removes_only_the_shared_component_and_caps_the_edit() -> None:
    axis = torch.tensor([1.0, 0.0, 0.0])
    values = torch.tensor([[4.0, 4.0, 3.0], [4.0, 4.0, 3.0], [4.0, 4.0, 3.0]])
    echo = torch.tensor([[10.0, 20.0, 0.0], [10.0, -20.0, 0.0], [10.0, 0.0, 0.0]])
    new = Escape(0.25).adjust(values, echo, axis)
    assert torch.equal(new[:, 0], values[:, 0])
    assert new[0, 1] == pytest.approx(2.75)
    assert new[0, 2] == 3
    assert torch.equal(new[1:], values[1:])
    for strength in [0.0, 1.1, float("nan")]:
        with pytest.raises(ValueError):
            Escape(strength)


def test_escape_requires_persistent_repetition_and_leaves_other_rows_untouched() -> (
    None
):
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
