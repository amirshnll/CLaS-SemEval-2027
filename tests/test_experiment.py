import json
from pathlib import Path

import pytest
import torch

from steering.competition import Model, Track
from steering.decoder import Precision, Runtime
from steering.experiment import Experiment, Settings
from steering.store import PlanStore


class TestExperiment:
    @pytest.mark.parametrize("device", [0, 1])
    def test_end_to_end_on_server(self, tmp_path: Path, device: int) -> None:
        if torch.cuda.device_count() <= device:
            pytest.skip("CUDA device unavailable")
        model = Model.SMOKE
        processor = Runtime.load(
            model.value,
            model.revision,
            Precision.FP16,
            torch.device("cuda", device),
        )
        root = tmp_path / "training"
        root.mkdir()
        (root / "en.txt").write_text(
            "the red door\nthe small house\nthe old tree\nthe green tea\n"
        )
        (root / "fa.txt").write_text(
            "در قرمز\nخانه کوچک\nدرخت کهنه\nچای سبز\n"
        )
        questions = tmp_path / "questions"
        questions.mkdir()
        (questions / "en.txt").write_text(
            "  What is gravity?\nHow does light travel?\n"
        )
        contrasts = tmp_path / "contrasts.tsv"
        contrasts.write_text("She can swim.\tShe cannot swim.\n")
        settings = Settings(model, Precision.FP16, Track("t2"), 2)
        key = model.identity("en", "fa", "fp16")
        plan_store = PlanStore(tmp_path / "plans")
        reports = tmp_path / "reports"
        job = Experiment(processor, settings, plan_store, reports)
        calibration = tmp_path / "calibration"
        calibration.mkdir()
        (calibration / "en.txt").write_text(
            "Why is ice cold?\nWhat causes rain?\nWhere is the Nile?\n"
        )
        job.prepare(key, root, calibration, contrasts, 4, 3, 4, [4, 6])
        prefix = json.loads((reports / key.pair / "prefix.json").read_text())
        assert prefix["questions"] == 3
        job.generate(key, questions, tmp_path / "outputs", 4)
        result = json.loads((tmp_path / "outputs/en_to_fa.json").read_text())
        assert len(result["results"]) == 2
        assert result["results"][0]["input"] == "  What is gravity?"
        assert result["model"] == str(model)
        for stage in ("discovery", "prefix", "calibration", "generation"):
            summary = json.loads(
                (reports / key.pair / stage / "summary.json").read_text()
            )
            assert summary["status"] == "completed"
            assert f"gpu{device}.power_w" in summary["metrics"]
        assert (reports / key.pair / "evidence.json").exists()
        assert (reports / key.pair / "generation.json").exists()

    def test_official_mode_rejects_truncation(self) -> None:
        with pytest.raises(ValueError):
            Settings(Model.AYA, Precision.BF16, Track("t2"), 2).validate_limit(
                4
            )
