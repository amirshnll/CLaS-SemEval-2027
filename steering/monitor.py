import csv
import itertools
import json
import math
import re
import subprocess
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from html import escape
from pathlib import Path
from statistics import fmean
from threading import Event, Thread
from time import monotonic

import psutil

from steering.metrics import Host, Metrics, Nvidia, Sensor


class SampleLog:
    def __init__(self) -> None:
        self.rows: list[tuple[float, Metrics]] = []
        self.names: set[str] = set()

    def append(self, elapsed: float, metrics: Metrics) -> None:
        self.names.update(metrics)
        self.rows.append((elapsed, metrics))

    def summary(self) -> dict[str, dict[str, float]]:
        result: dict[str, dict[str, float]] = {}
        for name in sorted(self.names):
            points = [(t, m.get(name)) for t, m in self.rows]
            values = [v for _, v in points if v is not None]
            stats: dict[str, float] = {"samples": len(values)}
            if values:
                stats.update(
                    {
                        "min": min(values),
                        "max": max(values),
                        "mean": fmean(values),
                    }
                )
                if name.endswith(".power_w"):
                    energy = coverage = 0.0
                    for (t, a), (end, b) in itertools.pairwise(points):
                        if a is not None and b is not None:
                            coverage += end - t
                            energy += (a + b) * (end - t) / 7200
                    stats.update(energy_wh=energy, coverage_s=coverage)
            result[name] = stats
        return result

    def export(self, folder: Path) -> None:
        with (folder / "samples.csv").open(
            "w", newline="", encoding="utf-8"
        ) as file:
            writer = csv.DictWriter(
                file, fieldnames=["elapsed_s", *sorted(self.names)]
            )
            writer.writeheader()
            for elapsed, row in self.rows:
                writer.writerow({"elapsed_s": elapsed, **row})
        Chart(self.rows).write(folder / "charts.svg", sorted(self.names))


class Chart:
    def __init__(self, rows: list[tuple[float, Metrics]]) -> None:
        self.rows = rows
        self.duration = max(rows[-1][0], 0.001)

    def panel(self, index: int, name: str) -> str:
        x = 24 + (index % 2) * 515
        y = 36 + (index // 2) * 162
        color = "#9b4518" if name.startswith("gpu1.") else "#12695e"
        series = [(t, row.get(name)) for t, row in self.rows]
        peak = max((v for _, v in series if v is not None), default=None)
        scale = max(peak or 0, 100 if name.endswith("_pct") else 0.001)
        path: list[str] = []
        command = "M"
        for t, v in series:
            if v is None:
                command = "M"
                continue
            path.append(
                f"{command}{t / self.duration * 465:.2f} "
                f"{100 - 90 * v / scale:.2f}"
            )
            command = "L"
        label = f"max {peak:.3g}" if peak is not None else "unavailable"
        return (
            f'<g transform="translate({x} {y})">'
            f'<text font-weight="bold">{escape(name)}</text>'
            f'<text x="465" text-anchor="end">{label}</text>'
            '<path d="M0 10V100H465" stroke="#b3bfca" fill="none"/>'
            f'<path d="{" ".join(path)}" fill="none" '
            f'stroke="{color}" stroke-width="2"/>'
            '<text y="120">0 s</text>'
            '<text x="465" y="120" text-anchor="end">'
            f"{self.duration:.2f} s</text></g>"
        )

    def write(self, path: Path, names: list[str]) -> None:
        panels = "".join(self.panel(i, name) for i, name in enumerate(names))
        height = 162 * ((len(names) + 1) // 2) + 40
        path.write_text(
            '<svg xmlns="http://www.w3.org/2000/svg" width="1030" '
            f'height="{height}" font-family="monospace" '
            'font-size="13" fill="#16293a">'
            '<rect width="100%" height="100%" fill="white"/>'
            f"{panels}</svg>",
            encoding="utf-8",
        )


class Monitor:
    def __init__(
        self,
        folder: Path,
        sensors: tuple[Sensor, ...] | None = None,
        interval: float = 1.0,
    ) -> None:
        if not math.isfinite(interval) or interval <= 0:
            raise ValueError("Invalid sampling interval")
        self.folder = folder
        self.sensors = sensors
        self.interval = interval

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", name):
            raise ValueError("Invalid stage name")
        folder = self.folder / name
        folder.mkdir(parents=True, exist_ok=False)
        sensors = (
            self.sensors
            if self.sensors is not None
            else (Host(folder), Nvidia())
        )
        log = SampleLog()
        errors: Counter[str] = Counter()
        stop = Event()
        started = datetime.now(UTC)
        start = monotonic()

        def sample() -> None:
            row: Metrics = {}
            now = monotonic() - start
            for sensor in sensors:
                try:
                    row.update(sensor.read())
                except (
                    OSError,
                    ValueError,
                    psutil.Error,
                    subprocess.SubprocessError,
                ):
                    errors[type(sensor).__name__] += 1
            log.append(now, row)

        def watch() -> None:
            deadline = start + self.interval
            while not stop.wait(max(0.0, deadline - monotonic())):
                sample()
                deadline += self.interval
                if deadline < monotonic():
                    deadline = monotonic() + self.interval
            sample()

        sample()
        thread = Thread(target=watch, daemon=True)
        thread.start()
        status = "failed"
        try:
            yield
            status = "completed"
        finally:
            stop.set()
            thread.join()
            report = {
                "stage": name,
                "status": status,
                "started_utc": started.isoformat(),
                "interval_s": self.interval,
                "elapsed_s": log.rows[-1][0],
                "sensor_errors": dict(errors),
                "metrics": log.summary(),
            }
            (folder / "summary.json").write_text(
                json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
            )
            log.export(folder)
