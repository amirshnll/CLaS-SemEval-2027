import tarfile
from io import BytesIO
from pathlib import Path

import pytest
import torch

from steering.ablation import AlignedSentences, MaskStudy, PredictionWindow
from steering.channels import Atlas, Channel


def test_window_aligned_with_the_last_labels() -> None:
    window = PredictionWindow.build(
        [[1, 2, 3, 4, 5], [6, 7, 8, 9, 10, 11]], torch.device("cpu"), 0, 2, 8
    )
    assert window.inputs.ids.tolist() == [[0, 1, 2, 3, 4], [6, 7, 8, 9, 10]]
    assert window.inputs.mask.tolist() == [[0, 1, 1, 1, 1], [1, 1, 1, 1, 1]]
    assert window.labels.tolist() == [[4, 5], [10, 11]]
    with pytest.raises(ValueError):
        PredictionWindow.build([[1, 2]], torch.device("cpu"), 0, 2, 8)
    with pytest.raises(ValueError):
        PredictionWindow.build([], torch.device("cpu"), 0, 2, 8)


def test_masked_loss_averages_token_costs_for_each_sentence() -> None:
    window = PredictionWindow.build(
        [[1, 0, 1], [0, 1, 0]], torch.device("cpu"), 0, 2
    )
    logits = torch.tensor(
        [[[2.0, -1.0], [-1.0, 2.0]], [[2.0, -1.0], [-1.0, 2.0]]]
    )
    assert window.loss(logits).tolist() == pytest.approx(
        [0.048587, 3.048587], abs=1e-5
    )


def test_controls_preserve_layer_counts_and_exclude_selected_neurons() -> None:
    selected = (Channel(1, 2, 0.8), Channel(3, 0, 0.7), Channel(3, 1, 0.6))
    study = MaskStudy(Atlas({"en": selected}), 8)
    assert study.peak("en") == 3
    masks = study.masks("en")
    assert set(masks) == {"all", "peak", "r0", "r1", "r2", "p0", "p1", "p2"}
    assert masks["peak"] == selected[1:]
    for i in range(3):
        random = masks[f"r{i}"]
        assert sorted(c.layer for c in random) == [1, 3, 3]
        assert all(
            (c.layer, c.index) not in {(s.layer, s.index) for s in selected}
            for c in random
        )
        assert tuple(c for c in random if c.layer == 3) == masks[f"p{i}"]


def test_archive_keeps_train_and_test_sentences_separate(
    tmp_path: Path,
) -> None:
    file = tmp_path / "archive.tar"
    with tarfile.open(file, "w") as archive:
        for split, text in (
            ("dev", "rain\nsun\n"),
            ("devtest", "rain\ncloud\n"),
        ):
            entry = tarfile.TarInfo(
                f"./flores200_dataset/{split}/eng_Latn.{split}"
            )
            entry.size = len(text)
            archive.addfile(entry, BytesIO(text.encode()))
    with tarfile.open(file) as archive:
        assert AlignedSentences.lines(archive, "en", "dev") == ["rain", "sun"]
        assert AlignedSentences.lines(archive, "en", "devtest") == [
            "rain",
            "cloud",
        ]
