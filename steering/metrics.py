import csv
import math
import os
import subprocess
from pathlib import Path
from time import monotonic
from typing import ClassVar, Protocol, TypeAlias

import psutil

Metrics: TypeAlias = dict[str, float | None]


class Sensor(Protocol):
    def read(self) -> Metrics: ...


class Nvidia:
    fields: ClassVar[dict[str, str]] = {
        "index": "index",
        "temperature.gpu": "temperature_c",
        "temperature.memory": "memory_temperature_c",
        "utilization.gpu": "utilization_pct",
        "utilization.memory": "memory_activity_pct",
        "memory.used": "vram_used_mib",
        "memory.total": "vram_total_mib",
        "power.draw": "power_w",
        "power.limit": "power_limit_w",
        "clocks.sm": "sm_mhz",
        "clocks.mem": "memory_mhz",
        "fan.speed": "fan_pct",
        "pstate": "pstate",
        "pcie.link.gen.current": "pcie_gen",
        "pcie.link.width.current": "pcie_lanes",
        "ecc.errors.uncorrected.volatile.total": "uncorrectable_ecc",
        "clocks_event_reasons.active": "clock_event_mask",
    }

    @staticmethod
    def _value(raw: str) -> float | None:
        value = raw.strip().removeprefix("P")
        try:
            number = (
                float(int(value, 16))
                if value.startswith("0x")
                else float(value)
            )
        except ValueError:
            return None
        return number if math.isfinite(number) else None

    @classmethod
    def parse(cls, report: str) -> Metrics:
        metrics: Metrics = {}
        for row in csv.reader(report.splitlines()):
            fields = dict(zip(cls.fields.values(), row, strict=True))
            prefix = f"gpu{int(fields.pop('index'))}."
            metrics.update(
                {prefix + key: cls._value(raw) for key, raw in fields.items()}
            )
        if not metrics:
            raise ValueError("No GPUs detected")
        return metrics

    def read(self) -> Metrics:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=" + ",".join(self.fields),
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        return self.parse(result.stdout)


class Counters:
    def __init__(self) -> None:
        self.previous: dict[str, tuple[float, float]] = {}

    def rate(self, name: str, total: float, now: float) -> float | None:
        previous = self.previous.get(name)
        self.previous[name] = (total, now)
        if previous is None:
            return None
        old, at = previous
        if total < old or now <= at:
            return None
        return (total - old) / (now - at)


class Host:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.process = psutil.Process()
        self.counters = Counters()
        self._prime = True

    def _cpu(self) -> Metrics:
        times = psutil.cpu_times_percent()
        usage = psutil.cpu_percent()
        cores = psutil.cpu_percent(percpu=True)
        speed = psutil.cpu_freq()
        temperatures = [
            item.current
            for key, group in psutil.sensors_temperatures().items()
            if key in {"coretemp", "k10temp", "cpu_thermal"}
            for item in group
        ]
        row: Metrics = {
            "cpu.utilization_pct": None if self._prime else usage,
            "cpu.frequency_mhz": speed.current if speed else None,
            "cpu.temperature_c": max(temperatures, default=None),
            "cpu.load_1m": os.getloadavg()[0],
        }
        for key in ("user", "system", "iowait", "steal"):
            row[f"cpu.{key}_pct"] = (
                None if self._prime else getattr(times, key, None)
            )
        for i, value in enumerate(cores):
            row[f"cpu.core{i}_pct"] = None if self._prime else value
        return row

    def read(self) -> Metrics:
        row = self._cpu()
        now = monotonic()
        mem = psutil.virtual_memory()
        swap = psutil.swap_memory()
        disk = psutil.disk_usage(str(self.path))
        io = psutil.disk_io_counters()
        net = psutil.net_io_counters()
        proc = self.process
        cpu = proc.cpu_times()
        cpu_rate = self.counters.rate("cpu", cpu.user + cpu.system, now)
        traffic = proc.io_counters()
        row.update(
            {
                "ram.used_mib": mem.used / 2**20,
                "ram.available_mib": mem.available / 2**20,
                "ram.utilization_pct": mem.percent,
                "swap.used_mib": swap.used / 2**20,
                "disk.free_gib": disk.free / 2**30,
                "disk.used_pct": disk.percent,
                "process.rss_mib": proc.memory_info().rss / 2**20,
                "process.threads": proc.num_threads(),
                "process.cpu_pct": None
                if cpu_rate is None
                else 100 * cpu_rate,
                "process.open_fds": proc.num_fds(),
            }
        )
        counts: dict[str, float] = {
            "net.rx_bytes": net.bytes_recv,
            "net.tx_bytes": net.bytes_sent,
            "net.errors": net.errin + net.errout,
            "net.drops": net.dropin + net.dropout,
            "process.read_bytes": traffic.read_bytes,
            "process.write_bytes": traffic.write_bytes,
        }
        if io:
            counts.update(
                {
                    "disk.read_bytes": io.read_bytes,
                    "disk.write_bytes": io.write_bytes,
                    "disk.read_ops": io.read_count,
                    "disk.write_ops": io.write_count,
                }
            )
        for key, count in counts.items():
            row[key + "_s"] = self.counters.rate(key, count, now)
        self._prime = False
        return row
