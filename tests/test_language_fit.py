import json
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

from steering.language_fit import Examples, WindowLabels


def test_repeated_outputs_share_a_group_and_test_questions_are_excluded(
    tmp_path: Path,
) -> None:
    prompts = tmp_path / "de.txt"
    prompts.write_text("Eins\nZwei\n")
    answers = tmp_path / "answers.json"
    answers.write_text(json.dumps(["answer one", "answer two"]))
    samples = Examples.collect([(prompts, [answers, answers])], ["Drei"])
    assert samples.questions == ["eins", "zwei"]
    assert samples.rows == [(0, "answer one"), (1, "answer two")]
    with pytest.raises(ValueError):
        Examples.collect([(prompts, [answers])], [" EINS  "])
    answers.write_text(json.dumps(["only one"]))
    with pytest.raises(ValueError):
        Examples.collect([(prompts, [answers])], [])


def test_late_labels_ignore_ambiguous_and_repetitive_windows() -> None:
    detector = Mock()
    detector.identify.side_effect = lambda text: {
        "say one thing in a natural way": "sw",
        "and here we go in another language": "en",
    }.get(text, "unk")
    sampler = WindowLabels(Mock(), detector, "sw")
    assert sampler.label("say one thing in a natural way") == 0
    assert sampler.label("and here we go in another language") == 1
    assert sampler.label("the same word over again " * 20) is None
    assert sampler.label("an unknown language sample here") is None
    assert sampler.label("113 254 174 221") is None
    assert detector.identify.call_count == 3


def test_future_text_does_not_enter_features_or_overwrite_question_ids() -> None:
    tokenizer = Mock()
    tokenizer.encode.return_value = list(range(72))
    tokenizer.batch_decode.return_value = [
        "this is a useful sentence",
        "the other one is long enough",
        "this is a useful sentence",
    ]
    detector = Mock()
    detector.identify.side_effect = ["sw", "de", "unk"]
    samples = Examples(["one", "two"], [(1, "abc")])
    data = WindowLabels(tokenizer, detector, "sw").collect(samples)
    assert data.questions.tolist() == [1, 1]
    assert data.exits.tolist() == [0.0, 1.0]
    assert data.prefixes[0, -8:].tolist() == list(range(8))
    assert data.prefixes[1, -16:].tolist() == list(range(16))
    assert torch.as_tensor(tokenizer.batch_decode.call_args.args[0])[
        0
    ].tolist() == list(range(8, 56))


def test_audit_scores_future_predictions_against_a_constant_forecast() -> None:
    stats = WindowLabels.report(
        torch.tensor([0.1, 0.2, 0.9, 0.8]), torch.tensor([0.0, 0.0, 1.0, 1.0]), 0.5
    )
    assert stats["brier"] == pytest.approx(0.025)
    assert stats["reference"] == pytest.approx(0.25)
    assert stats["positives"] == 2
    assert stats["wrong"] == 0


def test_ambiguous_chinese_labels_with_japanese_kana_are_not_exit_targets() -> None:
    detector = Mock()
    detector.identify.return_value = "zh"
    labels = WindowLabels(Mock(), detector, "ja")
    assert labels.label("水道は水上交通のための道を提供します。") is None
    assert labels.label("在城市的水道里有许多小型的船只。") == 1
    detector.identify.return_value = "ja"
    assert labels.label("水道は水上交通のための道を提供します。") == 0


def test_forecast_diagnostics_separate_departures_from_an_already_wrong_language() -> (
    None
):
    from steering.departure import Windows

    tokenizer = Mock()
    tokenizer.batch_decode.return_value = [
        "the first passage in the target",
        "already in another language",
        "in the target long enough",
        "abstain",
    ]
    detector = Mock()
    detector.identify.side_effect = ["sw", "de", "sw"]
    windows = Windows(
        torch.tensor([[-1] * 24 + list(range(8))] * 4),
        torch.tensor([1.0, 1.0, 0.0, 0.0]),
        torch.tensor([2, 4, 2, 5]),
    )
    sampler = WindowLabels(tokenizer, detector, "sw")
    report = sampler.audit(windows, torch.tensor([0.3, 0.9, 0.1, 0.1]), 0.2)
    assert report["all"]["windows"] == 4
    assert report["all"]["positives"] == 2
    assert report["target_prefix"]["windows"] == 2
    assert report["target_prefix"]["positives"] == 1
    assert report["target_prefix"]["wrong"] == 1
    assert report["target_prefix"]["questions"] == 1
    assert tokenizer.batch_decode.call_args.args[0] == [list(range(8))] * 4
    detector.identify.side_effect = ["de"] * 3
    report = sampler.audit(windows, torch.tensor([0.3, 0.9, 0.1, 0.1]), 0.2)
    assert report["target_prefix"] == {"windows": 0}
    with pytest.raises(ValueError):
        sampler.audit(windows, torch.tensor([0.1]), 0.2)
