import json
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
import torch

from steering.competition import Corpus, Model
from steering.decoder import Precision, Runtime
from steering.echo_training import EchoBank, EchoTraining
from steering.response_effect import Observation
from tests.models import TestModels


def corpus(path: Path) -> None:
    (path / "en.txt").write_text("First\nSecond\nUnseen\n")
    rows = [
        {
            "question_idx": i,
            "original_prompt": text,
            "input": text,
            "output": answer,
        }
        for i, (text, answer) in enumerate(
            [("First", "moja"), ("Second", "mbili"), ("Unseen", "tatu")]
        )
    ]
    doc = {
        "model": Model.LLAMA.value,
        "source_language": "en",
        "target_language": "sw",
        "results": rows,
    }
    (path / "en_to_sw.json").write_text(json.dumps(doc))


def training() -> EchoTraining:
    tokenizer = Mock()
    tokenizer.encode.side_effect = lambda text, add_special_tokens: (
        list(range(1, 14)) * (4 if text == "moja" else 6)
    )
    runtime = Runtime(
        TestModels.decoder("llama", 32), tokenizer, torch.device("cpu")
    )
    return EchoTraining(runtime, Mock(), Precision.FP16, "sw")


def test_calibration_keeps_only_training_answers_and_restores_decoder(
    tmp_path: Path,
) -> None:
    corpus(tmp_path)
    trainer = training()
    with patch.object(
        trainer.detector, "identify", side_effect=["sw", "de"]
    ) as identify:
        bank = trainer.fit(tmp_path, Corpus(tmp_path), ["en"], 2, batch=2)
    assert identify.call_count == 2
    assert bank.vectors.shape == (2, 16)
    assert bank.answers == 1 and bank.matches >= 16
    assert bank.excluded == frozenset(
        Observation.fingerprint(q) for q in ["First", "Second"]
    )
    bank.check(["Unseen"])
    with pytest.raises(ValueError, match="overlap"):
        bank.check(["  FIRST "])
    assert not any(
        m._forward_hooks for m in trainer.runtime.decoder.model.modules()
    )
    path = tmp_path / "echo.safetensors"
    bank.save(path)
    loaded = EchoBank.load(path, Precision.FP16, torch.device("cpu"))
    assert loaded.excluded == bank.excluded and loaded.target == "sw"
    assert torch.equal(loaded.vectors, bank.vectors)
    with pytest.raises(ValueError, match="precision"):
        EchoBank.load(path, Precision.BF16, torch.device("cpu"))


def test_padding_and_batch_boundaries_preserve_the_mean(
    tmp_path: Path,
) -> None:
    corpus(tmp_path)
    trainer = training()
    with patch.object(trainer.detector, "identify", return_value="sw"):
        single = trainer.fit(tmp_path, Corpus(tmp_path), ["en"], 2, batch=1)
        combined = trainer.fit(tmp_path, Corpus(tmp_path), ["en"], 2, batch=2)
    torch.testing.assert_close(
        single.vectors, combined.vectors, atol=1e-6, rtol=1e-4
    )
    assert combined.answers == 2 and combined.matches == single.matches


def test_calibration_rejects_misaligned_wrong_language_or_insufficient_data(
    tmp_path: Path,
) -> None:
    corpus(tmp_path)
    trainer = training()
    with patch.object(trainer.detector, "identify", return_value="es"):
        with pytest.raises(ValueError, match="contrast"):
            trainer.fit(tmp_path, Corpus(tmp_path), ["en"], 2, batch=2)
        with pytest.raises(ValueError):
            trainer.fit(tmp_path, Corpus(tmp_path), ["en"], 4, batch=2)
    (tmp_path / "en.txt").write_text("Other\nSecond\nUnseen\n")
    with pytest.raises(ValueError, match="alignment"):
        trainer.fit(tmp_path, Corpus(tmp_path), ["en"], 2, batch=2)
