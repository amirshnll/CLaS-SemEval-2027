import torch
from torch import Tensor, nn

from steering.escape import Escape
from steering.impact import ImpactProbe
from steering.recurrence import Recurrence


class PulseProbe(ImpactProbe):
    pulse_width = 4

    def scan(self, history: Recurrence) -> Tensor | None:
        if history.step == 72:
            return history.lag.new_tensor([24, 24])
        return None

    def choose(self, first: Tensor, values: Tensor) -> Tensor:
        return first.new_tensor([True, False])


def test_a_semantic_pulse_decays_on_accepted_rows_and_never_grants_later_lexical_edits() -> (
    None
):
    h = Recurrence(2, torch.device("cpu"), {99})
    axis = torch.tensor([1.0, 0.0])
    block = nn.Identity()
    probe = PulseProbe(torch.ones(2, 2, dtype=torch.bool))
    x = torch.tensor([[[1.0, 5.0]], [[1.0, 5.0]]])
    with Escape(0.7, min_matches=16).attach(block, h, axis, probe):
        block(x.expand(-1, 2, -1))
        changes = []
        for i in range(115):
            h.observe(torch.tensor([min(i, 78), min(i, 78)]))
            y = block(x)
            assert torch.equal(y[1], x[1])
            changes.append(float((x[0] - y[0]).norm()))
        assert h.lag.tolist() == [1, 1]
        assert [i + 1 for i, c in enumerate(changes) if c > 0] == [72, 73, 74, 75]
        assert changes[71] > changes[72] > changes[73] > changes[74]


def test_forked_treatment_resumes_the_pulse_but_control_and_finished_rows_do_not() -> (
    None
):
    h = Recurrence(2, torch.device("cpu"), {99})
    axis = torch.tensor([1.0, 0.0])
    block, shadow = nn.Identity(), nn.Identity()
    probe = PulseProbe(torch.ones(2, 2, dtype=torch.bool))
    x = torch.tensor([[[1.0, 5.0]], [[1.0, 5.0]]])
    escape = Escape(0.7, min_matches=16)
    with escape.attach(block, h, axis, probe) as state:
        block(x.expand(-1, 2, -1))
        for i in range(72):
            h.observe(torch.tensor([i, i]))
            block(x)
        rows = torch.tensor([0, 0])
        copy = h.fork(rows)
        with escape.attach(
            shadow,
            copy,
            axis,
            state=state.fork(rows),
            enabled=torch.tensor([False, True]),
        ):
            copy.observe(torch.tensor([72, 72]))
            y = shadow(x)
            assert torch.equal(y[0], x[0]) and not torch.equal(y[1], x[1])
            copy.observe(torch.tensor([73, 99]))
            assert torch.equal(shadow(x), x)
            h.observe(torch.tensor([72, 72]))
            assert torch.equal(block(x)[0], y[1])
