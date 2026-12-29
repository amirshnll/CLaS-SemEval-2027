from pathlib import Path

import pytest

from steering.metrics import Counters, Host, Nvidia


class TestNvidia:
    def test_both_devices_and_unknown_sensors(self) -> None:
        row = [
            "0",
            "40",
            "37",
            "80",
            "23",
            "123",
            "32768",
            "40.50",
            "250",
            "1250",
            "1107",
            "[N/A]",
            "P0",
            "3",
            "16",
            "0",
            "0x0000000000000000",
        ]
        parsed = Nvidia.parse(
            ",".join(row) + "\n" + ",".join(["1", "41", *row[2:]])
        )
        assert parsed["gpu0.utilization_pct"] == 80
        assert parsed["gpu1.temperature_c"] == 41
        assert parsed["gpu1.power_w"] == 40.5
        assert parsed["gpu1.fan_pct"] is None
        assert parsed["gpu0.pstate"] == 0

    def test_rejects_malformed_rows(self) -> None:
        with pytest.raises(ValueError):
            Nvidia.parse("0,12")


class TestHost:
    def test_counters_use_elapsed_time_not_polling_interval(self) -> None:
        rates = Counters()
        assert rates.rate("net", 10, 2.0) is None
        assert rates.rate("net", 30, 2.5) == 40
        assert rates.rate("net", 0, 3.0) is None

    def test_host_records_cpu_memory_disk_network_and_process(
        self, tmp_path: Path
    ) -> None:
        host = Host(tmp_path)
        host.read()
        row = host.read()
        for key in [
            "cpu.utilization_pct",
            "cpu.core0_pct",
            "ram.used_mib",
            "disk.free_gib",
            "net.rx_bytes_s",
            "process.rss_mib",
        ]:
            assert row[key] is not None
            assert float(row[key] or 0) >= 0
