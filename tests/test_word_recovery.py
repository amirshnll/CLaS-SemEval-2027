from dataclasses import replace

import pytest
import torch

from steering.phrase_guard import PhraseGuard
from steering.recovery import Memory
from steering.recurrence import Recurrence


def word_guard() -> PhraseGuard:
    return PhraseGuard.llama(
        {"Ġhabari": 21, "Ġ!": 22, "Ġ1": 23, "ri": 24, "Ġ": 25},
        32,
        torch.device("cpu"),
        [True, False],
        span=5,
        strength=0.4,
    )


def test_llama_guard_only_marks_words_and_checks_vocabulary_coverage() -> None:
    guard = word_guard()
    assert guard.words.nonzero().flatten().tolist() == [21]
    with pytest.raises(ValueError):
        PhraseGuard.llama(
            {"Ġa": 32}, 32, torch.device("cpu"), [True], span=5, strength=0.4
        )
    with pytest.raises(ValueError):
        PhraseGuard.llama(
            {"a": 1}, 32, torch.device("cpu"), [True], span=5, strength=0.4
        )
    with pytest.raises(ValueError):
        guard.delays(Recurrence(1, torch.device("cpu"), set()))


def test_repeated_phrase_edits_are_isolated_by_row_and_forecast() -> None:
    history = Recurrence(2, torch.device("cpu"), {0}, early=True)
    guard = word_guard()
    memory = Memory(
        history,
        torch.tensor([1.0, 0.0]),
        0.8,
        stable=True,
        short_cycles=True,
        phrases=guard,
    )
    block = torch.nn.Identity()
    x = torch.tensor([[[7.0, 5.0]]] * 2)
    with memory.attach(block) as state:
        block(torch.zeros_like(x))
        for token in [2, 3, 4, 5, 6, 21, 9, 2, 3, 4, 5]:
            history.observe(torch.tensor([token] * 2))
            assert torch.equal(block(x), x)
        rows = torch.tensor([1, 0, 0])
        fork = replace(
            memory, history=history.fork(rows), phrases=guard.fork(rows)
        )
        shadow = torch.nn.Identity()
        with fork.attach(shadow, state.fork(rows)):
            fork.history.observe(torch.tensor([6] * 3))
            preview = shadow(x[rows])
            assert history.step == 11
            history.observe(torch.tensor([6, 6]))
            edited = block(x)
            assert torch.equal(edited[0], torch.tensor([[7.0, 3.0]]))
            assert torch.equal(edited[1], x[1])
            assert torch.equal(preview, edited[rows])
        assert history.events() == [[], []]
    assert not block._forward_hooks and not shadow._forward_hooks
