from pathlib import Path

import pytest

from steering.cli import Command
from steering.competition import Model
from steering.meaning import Fidelity
from steering.ranking import Assessment, Ranking, Setting
from steering.tuning import Tuning, Windows


def test_opt_in_and_disjoint_training_windows() -> None:
    args = Command.parse(
        [
            "prepare",
            "--model",
            Model.LLAMA.value,
            "--track",
            "t2",
            "--source",
            "en",
            "--target",
            "fa",
            "--calibration-dir",
            "a",
            "--selection-dir",
            "b",
            "--offset",
            "64",
            "--samples",
            "64",
        ]
    )
    assert args.selection_dir == Path("b")
    assert args.offset == 64
    window = Windows(64, 64)
    assert window.sizes == (16, 64)
    assert window.take([str(i) for i in range(130)]) == [
        str(i) for i in range(64, 128)
    ]
    with pytest.raises(ValueError):
        window.take(["a", "b"])
    with pytest.raises(ValueError):
        Windows(-1, 64)


def result(layer: int, hits: int) -> Ranking:
    row = Fidelity(0.94, 0.12, 0.0, 0.0, False)
    return Ranking(
        Setting(layer, 16, 1.0, 4),
        tuple(Assessment(i < hits, row) for i in range(10)),
    )


def test_selects_for_consistency_and_rejects_complete_failure() -> None:
    screen = [result(10, 10), result(15, 8)]
    confirm = [result(10, 5), result(15, 9)]
    assert Tuning.choose(screen, confirm) == confirm[1]
    with pytest.raises(ValueError):
        Tuning.choose(screen, [])


def test_gain_gate_rejects_harmful_continuation_edits() -> None:
    assert not Tuning.enable(result(10, 9), result(10, 8))
    assert not Tuning.enable(result(10, 8), result(10, 8))
    assert Tuning.enable(result(10, 7), result(10, 9))
