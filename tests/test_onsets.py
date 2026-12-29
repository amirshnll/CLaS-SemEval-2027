from unittest.mock import Mock

import pytest
import torch

from steering.cues import TokenCues
from steering.language_fit import WindowLabels
from steering.onsets import Onsets


def evaluator(shared: bool = False) -> Onsets:
    tokenizer = Mock()
    tokenizer.decode.side_effect = lambda ids: "".join(
        f"abc日本語{i}" if token == 1 else f"defفارسی{i}"
        for i, token in enumerate(ids)
    )
    detector = Mock()
    detector.identify.side_effect = lambda text: (
        "ja" if text.startswith("abc") else "fa"
    )
    labels = WindowLabels(tokenizer, detector, "ja")
    cues = TokenCues(
        torch.tensor([0.0, 1.0, -1.0]),
        torch.tensor([False, False, True]),
        shared,
    )
    return Onsets(labels, "fa", cues)


def test_true_onset_is_scored_against_the_unmodified_continuation() -> None:
    audit = evaluator()
    ids = [1] * 10 + [2] * 8
    outcome = audit.measure(ids, [9, 10], [0])
    assert outcome.onsets == (11,)
    assert outcome.leads == (2,)
    assert not outcome.missed
    assert audit.measure(ids, [11], [0]).missed == (11,)
    assert audit.measure([2] * 14, [8], [0]).onsets == ()
    assert audit.measure([1] * 9 + [0] + ids, [8, 17], [0]).onsets == ()
    with pytest.raises(ValueError):
        audit.measure([1] * 10, [5, 3], [0])


def test_shared_script_needs_sustained_source_evidence() -> None:
    audit = evaluator(True)
    assert not audit.measure([1] * 9 + [2] + [1] * 9, [9], []).onsets
    result = audit.measure([1] * 9 + [2] * 4, [9], [])
    assert result.onsets == (10,)
    assert result.leads == (1,)


def test_nearby_switches_are_only_correct_at_the_forecast_token() -> None:
    audit = evaluator()
    ids = [1] * 10 + [2] * 8
    expected = audit.exact(ids, [{"step": 8, "lead": 3, "gain": 0.0}], [])
    assert expected.onsets == (11,)
    assert expected.warnings == (8,) and expected.leads == (3,)
    assert not expected.false_alarms and not expected.missed
    early = audit.exact(ids, [{"step": 8, "lead": 2, "gain": 0.0}], [])
    assert early.false_alarms == (8,)
    assert early.missed == (11,) and not early.leads
    ended = audit.exact(
        [1] * 9 + [0] + ids, [{"step": 8, "lead": 3, "gain": 0.0}], [0]
    )
    assert not ended.onsets and ended.false_alarms == (8,)


def test_reject_edited_streams_and_duplicate_or_invalid_warnings() -> None:
    audit = evaluator()
    ids = [1] * 10 + [2] * 8
    warning = {"step": 8.0, "lead": 3.0, "gain": 0.0}
    for row in [
        [warning, warning],
        [warning | {"gain": 5.0}],
        [warning | {"lead": 1.0}],
        [warning | {"lead": 2.5}],
        [warning | {"step": 19.0}],
    ]:
        with pytest.raises(ValueError):
            audit.exact(ids, row, [])
    assert audit.exact(ids, [], []).missed == (11,)
