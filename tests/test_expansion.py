from dataclasses import replace
from pathlib import Path

import pytest
import torch

from steering.answer_model import AnswerModel
from steering.competition import Model, Track
from steering.coverage import Coverage
from steering.decoder import Precision
from steering.expansion import Expansion
from steering.portfolio import Prompt


def estimates() -> AnswerModel:
    pairs = tuple(Coverage("ja").pairs)
    weights = torch.zeros(len(pairs) + 2, 4)
    for i, (s, t) in enumerate(pairs):
        weights[2 + i] = (0.12 if s == "fa" else 0.0) + (
            0.1 if t == "de" else 0.0
        )
    return AnswerModel(
        Model.LLAMA,
        Precision.FP16,
        pairs,
        frozenset({"seen"}),
        torch.zeros(2),
        torch.tensor([0.6, 0.7, 0.65, 0.2]),
        weights,
    )


def test_fill_all_three_destinations_without_moving_known_estimates(
    tmp_path: Path,
) -> None:
    model = estimates()
    extra = Expansion.missing(model.pairs)
    assert len(extra) == 20
    assert ("fa", "de") in extra and ("sw", "ru") in extra
    expanded = Expansion.extend(model)
    assert len(expanded.pairs) == 220
    assert expanded.excluded == model.excluded
    assert not Expansion.missing(expanded.pairs)
    assert torch.equal(expanded.weights[: len(model.weights)], model.weights)
    assert all(
        set(Track("t3", target).pairs()) <= set(expanded.pairs)
        for target in ("de", "ja", "ru")
    )
    assert len(model.pairs) == 200
    path = tmp_path / "expanded.safetensors"
    expanded.save(path)
    restored = AnswerModel.load(
        path, model.model, model.precision, torch.device("cpu")
    )
    questions = [
        Prompt("fa", "de", "q"),
        Prompt("sw", "de", "q"),
        Prompt("fa", "ru", "q"),
    ]
    a, b, c = restored.predict(questions, torch.zeros(3, 2))
    assert a.fluency > b.fluency
    assert b.fluency == pytest.approx(0.8)
    assert a.fluency - c.fluency == pytest.approx(0.1)
    assert Expansion.extend(expanded) is expanded


def test_reject_incomplete_or_duplicate_history_instead_of_guessing() -> None:
    model = estimates()
    with pytest.raises(ValueError):
        Expansion.extend(
            replace(model, pairs=model.pairs[1:], weights=model.weights[:-1])
        )
    with pytest.raises(ValueError):
        Expansion.missing((*model.pairs, model.pairs[0]))
    with pytest.raises(ValueError):
        Expansion.missing(tuple(Coverage("ja").pairs[:-1]))
