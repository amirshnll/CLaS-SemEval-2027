from unittest.mock import Mock

import pytest
import torch
from torch import Tensor

from steering.recurrence import Recurrence
from steering.semantic_memory import Passage, SemanticMemory


def window(
    size: int, threshold: float = 0.955
) -> tuple[SemanticMemory, Recurrence]:
    runtime = Mock()

    def decode(tokens: Tensor) -> list[str]:
        return ["This revised sentence remains clear"] * len(tokens)

    runtime.decode.side_effect = decode
    encoder = Mock()
    encoder.encode.return_value = torch.tensor([[1.0, 0.0]])
    history = Recurrence(size, torch.device("cpu"), set())
    history.step = 96
    memory = SemanticMemory(
        runtime, encoder, size, threshold, compact=True, corroborate=True
    )
    return memory, history


def passage(step: int, score: float, name: str) -> Passage:
    vector = torch.tensor([score, (1 - score**2) ** 0.5])
    return Passage(step, ("an", "earlier", "statement", name), vector)


def test_one_read_for_all_passage_scores(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    memory, history = window(12)
    for entries in memory.passages:
        entries.extend([passage(24, 0.95, "a"), passage(48, 0.94, "b")])
    reads: list[int] = []
    original = Tensor.tolist

    def observe(tensor: Tensor) -> object:
        if tensor.is_floating_point():
            reads.append(tensor.numel())
        return original(tensor)

    monkeypatch.setattr(Tensor, "tolist", observe)
    memory.scan(history)
    assert reads == [24]


def test_mixed_lengths_preserve_top_match_and_unique_support() -> None:
    memory, history = window(6)
    history.active[1] = False
    memory.passages[0] = [passage(24, 0.97, "a"), passage(72, 0.97, "b")]
    memory.passages[1] = [passage(48, 1, "a")]
    memory.passages[2] = [passage(48, 0.951, "a"), passage(72, 0.945, "a")]
    memory.passages[3] = [passage(24, 0.945, "a"), passage(48, 0.952, "b")]
    memory.passages[4] = [passage(72, 0.99, "a")]
    lag = memory.scan(history)
    assert lag is not None
    assert lag.tolist() == [72, 0, 0, 48, 24, 0]
    assert [len(row) for row in memory.events] == [1, 0, 0, 1, 1, 0]
    assert memory.events[3][0].similarity == pytest.approx(0.952)


def test_top_match_uses_the_same_float32_threshold_as_the_encoder() -> None:
    memory, history = window(2, 0.95)
    memory.passages[0] = [passage(48, 0.95, "a")]
    memory.passages[1] = [passage(48, 0.9499, "a")]
    lag = memory.scan(history)
    assert lag is not None
    assert lag.tolist() == [48, 0]
