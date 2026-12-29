from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

from steering.answer_model import AnswerModel, AnswerSample
from steering.competition import Model
from steering.decoder import Precision
from steering.portfolio import Prompt
from steering.quality import Ballot


def training() -> list[AnswerSample]:
    return [
        AnswerSample(
            Prompt("de", target, f"q{i}"),
            Ballot(target == "fr", 2, 2 if target == "fr" else 0),
            0.05 if target == "fr" else 0.8,
        )
        for target in ["fr", "sw"]
        for i in range(32)
    ]


def test_forecast_whole_answer_from_prompt_only_and_reject_training_overlap(
    tmp_path: Path,
) -> None:
    encoder = Mock()
    encoder.encode.side_effect = lambda texts: torch.tensor(
        [[1.0, 0.0]] * len(texts)
    )
    fitted = AnswerModel.fit(Model.LLAMA, Precision.FP16, training(), encoder)
    prompts = [Prompt("de", "fr", "new"), Prompt("de", "sw", "new")]
    features = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
    a, b = fitted.predict(prompts, features)
    assert a.fluency > b.fluency + 0.6
    assert a.language > b.language + 0.6
    assert a.repetition < b.repetition - 0.45
    assert a.quality > b.quality
    path = tmp_path / "predictor.safetensors"
    fitted.save(path)
    restored = AnswerModel.load(
        path, Model.LLAMA, Precision.FP16, features.device
    )
    assert restored.predict(prompts, features) == [a, b]
    with pytest.raises(ValueError):
        AnswerModel.load(path, Model.AYA, Precision.FP16, features.device)
    with pytest.raises(ValueError, match="overlap"):
        restored.predict([Prompt("de", "sw", " Q1 ")], features[:1])
    with pytest.raises(ValueError):
        restored.predict([Prompt("fr", "de", "new")], features[:1])


def test_reject_incomplete_or_duplicate_full_answer_labels() -> None:
    samples = training()
    with pytest.raises(ValueError):
        AnswerModel.fit(Model.AYA, Precision.FP16, samples * 2, Mock())
    with pytest.raises(ValueError):
        replace(samples[0], ballot=Ballot(True, None, 2))
    with pytest.raises(ValueError):
        replace(samples[0], repetition=-0.1)
