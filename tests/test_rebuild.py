from pathlib import Path

import pytest

from clas.languages import TRACK_LANGS
from steering.competition import Model
from steering.rebuild import Inputs, Recipe


def test_dry_run_covers_all_specialists_and_both_releases(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    job = Recipe(tmp_path / "empty", tmp_path / "out", 3)
    job.run(dry_run=True)
    lines = capsys.readouterr().out.splitlines()
    assert not job.work.exists() and not job.out.exists()
    assembly = next(line for line in lines if "steering.assemble " in line)
    for model in (Model.LLAMA, Model.AYA):
        for target in ("fa", "ja"):
            assert f"--specialist {model.value} en {target} " in assembly
        chosen = [line for line in lines if f"--model {model.value} " in line]
        assert any("--method routed " in line for line in chosen)
        for stage in (
            "moments",
            "coverage",
            "transfer",
            "routing",
            "campaign",
            "suite",
            "deployment",
            "expansion",
            "fit_release",
        ):
            assert sum(f"steering.{stage} " in line for line in chosen) == 1
        assert any(
            "steering.expansion " in line and "--device cuda:3" in line
            for line in chosen
        )
        assert "--device 3" in chosen[-1]
    assert sum("steering.onset " in line for line in lines) == 2
    assert sum("steering prepare " in line for line in lines) == 2


def test_probe_inventory_is_self_contained(tmp_path: Path) -> None:
    Inputs(tmp_path).prompts()
    for name in ("probes", "confirmation"):
        for code in TRACK_LANGS:
            path = tmp_path / name / f"{code}.txt"
            assert len(set(path.read_text().splitlines())) == 4
    for category, size in (
        ("calibration", 8),
        ("selection", 12),
        ("guard", 24),
    ):
        assert (
            len((tmp_path / category / "en.txt").read_text().splitlines())
            == size
        )


def test_rebuild_refuses_existing_components_before_downloading(
    tmp_path: Path,
) -> None:
    job = Recipe(tmp_path / "empty", tmp_path / "release", 0)
    (job.out / "aya").mkdir(parents=True)
    with pytest.raises(FileExistsError):
        job.run()
    assert not job.work.exists()


def test_refuse_tampered_flores_archive(tmp_path: Path) -> None:
    archive = tmp_path / "train.tar.gz"
    archive.write_bytes(b"bad")
    with pytest.raises(ValueError, match="FLORES"):
        Inputs(tmp_path).extract(archive)
    assert not (tmp_path / "train").exists()
