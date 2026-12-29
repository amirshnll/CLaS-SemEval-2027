from unittest.mock import Mock

import pytest
import torch

from steering.answer_model import Expectation
from steering.recurrence import Recurrence
from steering.regulation import Adjustment, Regulator, Trial
from steering.semantic_memory import SemanticMemory
from steering.token_control import TokenControl


def test_repetition_and_language_loss_request_opposite_corrections() -> None:
    stable = Trial.decide(24, Expectation(0.9, 0.9, 1, 0), None)
    drift = Trial.decide(24, Expectation(0.9, 0.9, 0.1, 0), None)
    cycle = Trial.decide(24, Expectation(0.9, 0.3, 1, 0.7), None)
    off_topic = Trial.decide(24, Expectation(0.4, 0.9, 1, 0), None)
    assert stable.after == Adjustment()
    assert 1 < drift.after.scale <= 1.2 and 0 < drift.after.mix <= 0.2
    assert 0.75 <= cycle.after.scale < 1 and cycle.after.mix == 0
    assert off_topic.after.scale < 1
    recovered = Trial.decide(48, stable.score, drift)
    assert recovered.after == Adjustment() and not recovered.rollback


@pytest.mark.parametrize(
    "observed",
    [
        Expectation(0.5, 0.95, 1, 0),
        Expectation(0.95, 0.4, 1, 0.4),
        Expectation(0.85, 0.85, 0.45, 0),
    ],
)
def test_bad_tradeoff_rolls_back_even_when_one_objective_improves(
    observed: Expectation,
) -> None:
    first = Trial.decide(24, Expectation(0.8, 0.8, 0.5, 0), None)
    assert first.after != Adjustment()
    second = Trial.decide(48, observed, first)
    assert second.rollback and second.after == first.before
    assert second.before == first.after
    assert second.utility == pytest.approx(observed.quality)
    with pytest.raises(ValueError):
        Trial.decide(48, observed, second)


def test_memory_reuses_answer_embeddings_and_isolates_previews() -> None:
    detector, runtime, encoder = Mock(), Mock(), Mock()
    detector.identify.side_effect = ["de", "sw"]
    runtime.decode.return_value = [
        "Eine Antwort auf Deutsch",
        "maji mengi " * 7,
    ]
    encoder.encode.return_value = torch.eye(2)
    estimates = [Expectation(0.9, 0.9, 0.9, 0.1)] * 3
    vectors = torch.eye(2)[[0, 0, 1]]
    loop = Regulator(("sw", "fr", "sw"), vectors, estimates, detector)
    memory = SemanticMemory(runtime, encoder, 3, compact=True, regulator=loop)
    h = Recurrence(3, vectors.device, set())
    h.active[1] = False
    for i in range(24):
        h.observe(torch.tensor([i, i, 1]))
    memory.scan(h)
    assert [len(row) for row in loop.trials] == [1, 0, 1]
    encoder.encode.assert_called_once()
    assert loop.scale[0] > 1 and loop.scale[1] == 1 and loop.scale[2] < 1
    assert loop.mix[0] > 0 and not loop.mix[1:].any()
    assert loop.trials[2][0].score.repetition > 0.5
    control = TokenControl.build(estimates, vectors.device, scale=loop.scale)
    delta = torch.ones_like(vectors)
    states = torch.zeros((3, 1, 2))
    live = control.adjust(h, states, delta, torch.ones(3))
    assert live[0] > 1 and live[1] == 0 and live[2] < 1
    rows = torch.tensor([2, 0, 0])
    preview = control.fork(rows)
    memory.reset()
    assert loop.trials == [[], [], []] and not loop.mix.any()
    assert loop.scale.tolist() == [1.0] * 3
    assert torch.equal(
        preview.adjust(h.fork(rows), states[rows], delta[rows], torch.ones(3)),
        live[rows],
    )


def test_no_language_rescue_from_numbers_and_punctuation_alone() -> None:
    detector, runtime, encoder = Mock(), Mock(), Mock()
    runtime.decode.return_value = ["12.5 + 56 = 68.5"]
    encoder.encode.return_value = torch.eye(1)
    loop = Regulator(
        ("sw",), torch.eye(1), [Expectation(0.9, 0.9, 0.2, 0.1)], detector
    )
    memory = SemanticMemory(runtime, encoder, 1, compact=True, regulator=loop)
    h = Recurrence(1, torch.device("cpu"), set())
    for i in range(24):
        h.observe(torch.tensor([i]))
    memory.scan(h)
    assert not loop.mix.any()
    detector.identify.assert_not_called()


@pytest.mark.parametrize(
    "label,text",
    [
        ("unk", "Calculated pressure 0.1 to 0.2 bar (1.5 to 3 psi)"),
        (
            "en",
            (
                "Transport routes and ports. "
                "Several transport routes and ports are nearby."
            ),
        ),
    ],
)
def test_uncertain_language_and_isolated_headings_do_not_trigger_corrections(
    label: str, text: str
) -> None:
    detector = Mock()
    detector.identify.return_value = label
    loop = Regulator(
        ("en",), torch.eye(1), [Expectation(0.9, 0.9, 0.8, 0.1)], detector
    )
    history = Recurrence(1, torch.device("cpu"), set())
    for i in range(24):
        history.observe(torch.tensor([i]))
    loop.observe(history, [0], [text], torch.eye(1), [0], 24)
    assert loop.trials[0][0].after == Adjustment()
    for i in range(24):
        history.observe(torch.tensor([i + 24]))
    loop.observe(history, [0], [text], torch.eye(1), [24], 24)
    assert loop.scale[0] < 1 and loop.mix[0] == 0
