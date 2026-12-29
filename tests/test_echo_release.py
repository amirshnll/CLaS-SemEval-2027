import torch

from steering.echo_control import EchoControl
from steering.recurrence import Recurrence


def test_persistent_repetition_outlasts_a_brief_interruption() -> None:
    h = Recurrence(2, torch.device("cpu"), set())
    ctrl = EchoControl.build(
        0,
        torch.tensor([0.0, 1.0]),
        torch.tensor([[1.0, 0.0], [1.0, 0.0]]),
        [0.8, 0.8],
    )
    for i in range(160):
        h.observe(torch.tensor([i % 7, i % 7]))
        strength = ctrl.observe(h)
    assert strength.tolist() == [1.0, 1.0]
    for i in range(16):
        h.observe(torch.tensor([160 + i, (160 + i) % 7]))
        strength = ctrl.observe(h)
    assert 0.45 < strength[0] < 0.6
    for i in range(16, 40):
        h.observe(torch.tensor([160 + i, (160 + i) % 7]))
        strength = ctrl.observe(h)
    assert strength.tolist() == [0.0, 1.0]


def test_one_accidental_match_never_moves_the_hidden_state() -> None:
    h = Recurrence(1, torch.device("cpu"), set())
    ctrl = EchoControl.build(
        0, torch.tensor([0.0, 1.0]), torch.tensor([[1.0, 0.0]]), [0.8]
    )
    for i in [*range(150), *range(120, 126), 161, 162]:
        h.observe(torch.tensor([i]))
        assert not ctrl.observe(h).any()
