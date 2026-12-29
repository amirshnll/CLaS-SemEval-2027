import csv
import json
from pathlib import Path
from time import sleep
from xml.etree import ElementTree

import pytest

from steering.metrics import Metrics
from steering.monitor import Monitor, SampleLog


class Simulated:
    def read(self) -> Metrics:
        return {
            "gpu0.power_w": 36.0,
            "gpu1.power_w": 72.0,
            "cpu.temperature_c": None,
            "cpu.utilization_pct": 40.0,
        }


class Broken:
    def read(self) -> Metrics:
        raise OSError("no sensor")


class TestMonitor:
    def test_energy_integrates_actual_intervals_without_bridging_gaps(
        self,
    ) -> None:
        log = SampleLog()
        for t, p in [(0.0, 100.0), (2.0, 200.0), (6.0, None), (7.0, 250.0)]:
            log.append(t, {"gpu0.power_w": p})
        metric = log.summary()["gpu0.power_w"]
        assert metric["energy_wh"] == pytest.approx(300 / 3600)
        assert metric["max"] == 250
        assert metric["coverage_s"] == 2

    def test_records_both_devices_on_error(self, tmp_path: Path) -> None:
        monitor = Monitor(tmp_path, (Simulated(), Broken()), 0.02)
        with (
            pytest.raises(RuntimeError, match="failed workload"),
            monitor.stage("analysis"),
        ):
            sleep(0.06)
            raise RuntimeError("failed workload")
        path = tmp_path / "analysis"
        report = json.loads((path / "summary.json").read_text())
        assert report["status"] == "failed"
        assert report["sensor_errors"]["Broken"] >= 1
        assert report["metrics"]["gpu1.power_w"]["mean"] == 72
        assert report["metrics"]["cpu.temperature_c"]["samples"] == 0
        with (path / "samples.csv").open() as file:
            rows = list(csv.DictReader(file))
        assert len(rows) >= 3
        assert rows[0]["gpu0.power_w"] == "36.0"
        assert rows[0]["cpu.temperature_c"] == ""
        ElementTree.parse(path / "charts.svg")

    def test_protects_existing_reports(self, tmp_path: Path) -> None:
        monitor = Monitor(tmp_path, (Simulated(),))
        with monitor.stage("one"):
            pass
        with pytest.raises(FileExistsError), monitor.stage("one"):
            pass
        with pytest.raises(ValueError), monitor.stage("../outside"):
            pass

    def test_rejects_nonpositive_interval(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError):
            Monitor(tmp_path, (), 0)
