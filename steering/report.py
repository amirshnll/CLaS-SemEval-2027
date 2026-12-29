import argparse
import csv
import json
from dataclasses import dataclass
from html import escape
from pathlib import Path

from steering.monitor import Chart, SampleLog


@dataclass(frozen=True)
class Stage:
    name: str
    timestamp: str
    status: str
    errors: int
    log: SampleLog

    @classmethod
    def load(cls, run: Path, path: Path) -> "Stage":
        meta = json.loads(path.read_text(encoding="utf-8"))
        samples = SampleLog()
        with path.with_name("samples.csv").open(
            encoding="utf-8", newline=""
        ) as file:
            for row in csv.DictReader(file):
                elapsed = float(row.pop("elapsed_s"))
                samples.append(
                    elapsed,
                    {k: float(v) if v else None for k, v in row.items()},
                )
        if not samples.rows:
            raise ValueError(f"No samples in {path.parent}")
        name = f"{run.name} / {path.parent.relative_to(run)}"
        return cls(
            name,
            meta["started_utc"],
            meta["status"],
            sum(meta["sensor_errors"].values()),
            samples,
        )

    @staticmethod
    def _value(
        metrics: dict[str, dict[str, float]], key: str, stat: str
    ) -> str:
        value = metrics.get(key, {}).get(stat)
        if value is None:
            return "unavailable"
        return f"{value:.4f}" if stat == "energy_wh" else f"{value:,.1f}"

    def render(self) -> str:
        stats = self.log.summary()

        def metric(name: str, stat: str = "max") -> str:
            return self._value(stats, name, stat)

        devices = sorted(
            {key.partition(".")[0] for key in stats if key.startswith("gpu")}
        )
        table = ""
        for gpu in devices:
            table += (
                f"<tr><th>{escape(gpu.upper())}</th>\n"
                "             <td>"
                f"{metric(gpu + '.utilization_pct', 'mean')}</td>"
                f"<td>{metric(gpu + '.utilization_pct')}</td>\n"
                f"             <td>{metric(gpu + '.temperature_c')}</td>"
                f"<td>{metric(gpu + '.vram_used_mib')}</td>\n"
                f"             <td>{metric(gpu + '.power_w')}</td>"
                f"<td>{metric(gpu + '.power_w', 'energy_wh')}</td></tr>"
            )
        table += (
            "<tr><th>CPU</th>"
            f"<td>{metric('cpu.utilization_pct', 'mean')}</td>\n"
            f"            <td>{metric('cpu.utilization_pct')}</td>"
            f"<td>{metric('cpu.temperature_c')}</td>\n"
            f"            <td>{metric('ram.used_mib')}</td>"
            '<td colspan="2">unavailable</td></tr>'
        )
        sections = ""
        chart = Chart(self.log.rows)
        groups: dict[str, list[str]] = {
            "Utilization and temperature": [],
            "GPU memory, clocks and power": [],
            "CPU cores": [],
            "Host and process": [],
        }
        for key in sorted(stats):
            if key.startswith("cpu.core"):
                group = "CPU cores"
            elif key.endswith((".temperature_c", ".utilization_pct")):
                group = "Utilization and temperature"
            elif key.startswith("gpu"):
                group = "GPU memory, clocks and power"
            else:
                group = "Host and process"
            groups[group].append(key)
        for group, names in groups.items():
            if not names:
                continue
            panels = "".join(
                chart.panel(i, key) for i, key in enumerate(names)
            )
            height = 162 * ((len(names) + 1) // 2) + 40
            sections += (
                f"<details><summary>{group}</summary>"
                f'<svg viewBox="0 0 1030 {height}" font-size="13" '
                'font-family="monospace" fill="#192d3a">'
                f"{panels}</svg></details>"
            )
        return (
            '<section><div class="line">'
            f"{escape(self.timestamp)} · {escape(self.status)} · "
            f"{self.log.rows[-1][0]:.2f} s · {len(self.log.rows)} samples · "
            f"{self.errors} sensor errors</div>\n"
            f"            <h2>{escape(self.name)}</h2>"
            '<div class="scroll"><table>\n'
            "            <thead><tr><th>Device</th><th>Mean %</th>"
            "<th>Peak %</th><th>Peak °C</th><th>Peak MiB</th>"
            "<th>Peak W</th><th>Est. Wh</th></tr></thead>\n"
            f"            <tbody>{table}</tbody></table></div>"
            f"{sections}</section>"
        )


@dataclass(frozen=True)
class Report:
    roots: list[Path]

    def write(self, path: Path, title: str) -> None:
        stages = [
            Stage.load(root, file)
            for root in self.roots
            for file in root.rglob("summary.json")
            if file.with_name("samples.csv").is_file()
        ]
        if not stages:
            raise ValueError("No monitoring data found")
        body = "".join(
            stage.render()
            for stage in sorted(stages, key=lambda s: s.timestamp)
        )
        safe = escape(title)
        html = (
            '<!doctype html><html lang="en"><meta charset="utf-8">\n'
            '        <meta name="viewport" content="width=device-width, '
            f'initial-scale=1"><title>{safe}</title>\n'
            "        <style>\n"
            "        body{font:16px/1.5 system-ui;color:#162c3e;"
            "background:#f3f6f7;max-width:1070px;margin:40px auto;"
            "padding:0 12px}\n"
            "        h1{margin:6px 0;letter-spacing:-.03em}"
            "h2{font-size:18px;margin:3px 0 16px;overflow-wrap:anywhere}\n"
            "        .line{font-size:13px;color:#37685d}"
            "section{margin-top:20px;padding:24px;border:1px solid #d5dee0;"
            "background:white;border-radius:12px}\n"
            "        .scroll{overflow:auto}"
            "table{width:100%;margin-bottom:20px;"
            "border-collapse:collapse;font-variant-numeric:tabular-nums}\n"
            "        td,th{text-align:right;padding:8px;white-space:nowrap;"
            "border-bottom:1px solid #e3eaee}th:first-child{text-align:left}\n"
            "        thead{font-size:13px;color:#435e6c;background:#f2f6f9}"
            "summary{padding:8px;cursor:pointer;color:#115e54}\n"
            "        svg{width:100%;min-width:660px}"
            "details{overflow:auto;border-top:1px solid #edf2f2}\n"
            "        </style>\n"
            '        <body><div class="line">CLaS &nbsp; / &nbsp; '
            f"RESOURCE PROFILE &nbsp; / &nbsp; {len(stages)} STAGES</div>\n"
            f"        <h1>{safe}</h1><p>All times in UTC. "
            "CPU memory is system RAM. GPU memory is device VRAM.\n"
            "        Samples cover the entire host, "
            "including concurrent jobs. Do not sum energy "
            "across overlapping intervals.\n"
            "        Peaks between samples may be missed. "
            f"Open each section for time series.</p>{body}</body></html>"
        )
        path.write_text(html, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--title", default="Hardware utilization")
    args = parser.parse_args()
    Report(args.runs).write(args.out, args.title)


if __name__ == "__main__":
    main()
