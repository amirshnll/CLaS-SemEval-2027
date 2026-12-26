from pathlib import Path

import pytest

from steering.metrics import Metrics
from steering.monitor import Monitor
from steering.report import Report


class Devices:
    def read(self) -> Metrics:
        return {
            "gpu0.power_w": 40.0,
            "gpu1.power_w": 71.0,
            "gpu0.utilization_pct": 14.0,
            "gpu1.utilization_pct": 90.0,
            "cpu.temperature_c": None,
            "cpu.utilization_pct": 55.0,
        }


class TestReport:
    def test_self_contained_report_includes_stages_and_escapes_text(
        self, tmp_path: Path
    ) -> None:
        folder = tmp_path / "run"
        for stage in ("generation", "calibration"):
            with Monitor(folder / "en_to_fa", (Devices(),)).stage(stage):
                pass
        out = tmp_path / "dashboard.html"
        Report([folder]).write(out, "<unsafe>")
        html = out.read_text()
        assert "generation" in html and "calibration" in html
        assert "gpu1.power_w" in html and "gpu0.power_w" in html
        assert "cpu.utilization_pct" in html
        assert "unavailable" in html
        assert "<unsafe>" not in html and "&lt;unsafe&gt;" in html
        assert "<svg" in html and "<script" not in html

    def test_rejects_empty_runs(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError):
            Report([tmp_path]).write(tmp_path / "report.html", "run")
