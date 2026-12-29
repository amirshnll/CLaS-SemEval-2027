from dataclasses import replace
from unittest.mock import Mock

import pytest
import torch

from steering.adaptive import Option
from steering.opening import BoundaryPolicy, Opening
from steering.portfolio import Prompt
from steering.token_control import Envelope


def test_only_intervenes_on_confirmed_language_recovery() -> None:
    base = Opening("en", 0.9, 0.0, 0.0)
    candidate = Opening("sw", 0.82, 0.04, 0.0)
    policy = BoundaryPolicy("sw")
    assert policy.review(base) and policy.prefer(base, candidate)
    assert not policy.review(candidate)
    assert not policy.prefer(candidate, candidate)
    for alternative in [
        replace(candidate, language="unk"),
        replace(candidate, language="fr"),
        replace(candidate, similarity=0.65),
        replace(candidate, repetition=0.41),
    ]:
        assert not policy.prefer(base, alternative)
    assert policy.option == Option("stream", 16, 6.5)
    assert BoundaryPolicy("ko").option == Option("stream", 16, 5.25)
    assert policy.envelope == Envelope(1.0, 0.8, 0.2, 0.0)


def test_fluency_repair_preserves_numbers_topic_and_language() -> None:
    policy = BoundaryPolicy("fa")
    base = Opening("fa", 0.91, 0.21, 0.0)
    better = replace(base, repetition=0.04)
    assert policy.review(base) and policy.prefer(base, better)
    for alternative in [
        replace(better, similarity=0.82),
        replace(better, language="ar"),
        replace(better, missing_numbers=1.0),
        replace(better, repetition=0.19),
    ]:
        assert not policy.prefer(base, alternative)
    assert not policy.prefer(better, base)


def test_openings_use_meaning_and_ignore_sparse_language_clues() -> None:
    detector = Mock()
    detector.identify.return_value = "sw"
    prompts = [Prompt("de", "sw", "15 Grad"), Prompt("de", "sw", "3 Grad")]
    rows = Opening.measure(
        prompts,
        ["Joto ni nyuzi 15 leo", "3"],
        torch.eye(2),
        torch.tensor([[2.0, 0.0], [1.0, 0.0]]),
        detector,
    )
    assert rows == [
        Opening("sw", 1.0, 0.0, 0.0),
        Opening("unk", 0.0, 0.0, 0.0),
    ]
    detector.identify.assert_called_once()
    with pytest.raises(ValueError):
        Opening.measure(
            prompts, ["a", "b"], torch.eye(2), torch.ones(1, 2), detector
        )
    with pytest.raises(ValueError):
        Opening("sw", float("nan"), 0.0, 0.0)
