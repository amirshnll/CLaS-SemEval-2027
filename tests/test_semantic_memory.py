from unittest.mock import Mock

import pytest
import torch

from steering.recurrence import Recurrence
from steering.semantic_memory import SemanticMemory


def advance(h: Recurrence, length: int) -> None:
    for _ in range(length):
        h.observe(torch.arange(len(h.active)) + 100 * h.step + 1)


def test_same_meaning_without_a_shared_token_can_trigger_a_semantic_echo() -> (
    None
):
    runtime, encoder = Mock(), Mock()
    runtime.decode.side_effect = [
        ["Maji ni muhimu kwa mwili wetu", "First idea about another topic"],
        [
            "Mwili wetu unahitaji maji mengi",
            "A different explanation about another topic",
        ],
    ]
    encoder.encode.side_effect = [
        torch.eye(2),
        torch.tensor([[0.99, 0.01], [1.0, 0.0]]),
    ]
    h = Recurrence(2, torch.device("cpu"), {0})
    m = SemanticMemory(runtime, encoder, 2)
    advance(h, 23)
    assert m.scan(h) is None
    runtime.decode.assert_not_called()
    advance(h, 1)
    assert m.scan(h) is None
    advance(h, 24)
    assert h.lag.tolist() == [0, 0]
    lag = m.scan(h)
    assert lag is not None and lag.tolist() == [24, 0]
    assert m.events[0][0].step == 48 and m.events[0][0].similarity > 0.95
    assert not m.events[1]
    m.reset()
    assert m.events == [[], []]


def test_exclude_similar_topics_new_numbers_and_exact_duplicates() -> None:
    runtime, encoder = Mock(), Mock()
    runtime.decode.side_effect = [
        [
            "Bake the bread for 30 minutes",
            "same thing in different paragraphs",
            "Pour water in the glass",
            "We need more clean water",
        ],
        [
            "Bake the bread for 45 minutes",
            "Same thing in different paragraphs!",
            "Heat the water in a pot",
            "Water is needed for everyone",
        ],
    ]
    encoder.encode.side_effect = [
        torch.eye(4),
        torch.tensor(
            [[1.0, 0, 0, 0], [0, 1.0, 0, 0], [0.4, 0, 0.91, 0], [0, 0, 0, 1.0]]
        ),
    ]
    h = Recurrence(4, torch.device("cpu"), {0})
    m = SemanticMemory(runtime, encoder, 4)
    advance(h, 24)
    m.scan(h)
    advance(h, 24)
    h.active[-1] = False
    assert m.scan(h) is None
    assert all(not row for row in m.events)
    with pytest.raises(ValueError):
        SemanticMemory(runtime, encoder, 4, threshold=1.1)


def test_semantic_memory_stays_within_the_activation_buffer() -> None:
    runtime, encoder = Mock(), Mock()
    runtime.decode.side_effect = [
        ["This is one initial claim"],
        ["This is an unrelated observation"],
        ["Another way of stating that initial claim"],
    ]
    encoder.encode.side_effect = [
        torch.tensor([[1.0, 0.0]]),
        torch.tensor([[0.0, 1.0]]),
        torch.tensor([[1.0, 0.0]]),
    ]
    h = Recurrence(1, torch.device("cpu"), set(), horizon=32)
    m = SemanticMemory(runtime, encoder, 1)
    for _ in range(3):
        advance(h, 24)
        assert m.scan(h) is None


def test_compact_memory_reuses_exact_text_and_keeps_original_row_indices() -> (
    None
):
    runtime, encoder = Mock(), Mock()
    first = "The cat is sleeping outside"
    second = "The same cat sleeps outdoors"
    runtime.decode.side_effect = [[first, first], [second, first]]
    encoder.encode.side_effect = [
        torch.tensor([[2.0, 0.0]]),
        torch.tensor([[1.0, 0.0]]),
    ]
    h = Recurrence(3, torch.device("cpu"), {0})
    m = SemanticMemory(runtime, encoder, 3, compact=True)
    h.active[1] = False
    advance(h, 24)
    assert m.scan(h) is None
    assert torch.equal(
        runtime.decode.call_args.args[0], h.tokens[[0, 2], -24:]
    )
    advance(h, 24)
    lag = m.scan(h)
    assert lag is not None and lag.tolist() == [24, 0, 0]
    assert [len(row) for row in m.passages] == [2, 0, 2]
    assert [c.args[0] for c in encoder.encode.call_args_list] == [
        [first],
        [second],
    ]
    assert (m.encoded, m.reused, m.inactive) == (2, 2, 2)
    h.active.fill_(False)
    advance(h, 24)
    assert m.scan(h) is None
    assert runtime.decode.call_count == encoder.encode.call_count == 2
    assert m.inactive == 5
    m.reset()
    assert (m.encoded, m.reused, m.inactive) == (0, 0, 0)


def test_compact_memory_never_reuses_vectors_between_runs() -> None:
    runtime, encoder = Mock(), Mock()
    runtime.decode.return_value = ["same"]
    encoder.encode.side_effect = [torch.eye(2)[:1], torch.eye(2)[1:]]
    m = SemanticMemory(runtime, encoder, 1, compact=True)
    h = Recurrence(1, torch.device("cpu"), set())
    advance(h, 24)
    m.scan(h)
    advance(h, 24)
    m.scan(h)
    assert m.reused == 1 and encoder.encode.call_count == 1
    m.reset()
    m.scan(h)
    assert encoder.encode.call_count == 2
    assert m.passages[0][0].vector.tolist() == [0, 1]
