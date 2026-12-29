import argparse
import hashlib
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import torch

from steering.competition import Model
from steering.coverage import Coverage
from steering.decoder import Precision
from steering.monitor import Monitor
from steering.prefix import Prefix
from steering.store import Identity, PlanStore


@dataclass(frozen=True)
class Specialist:
    model: Model
    source: str
    target: str
    store: PlanStore


@dataclass(frozen=True)
class Assembly:
    coverage: Coverage
    precision: Precision
    llama: PlanStore
    aya: PlanStore

    def routes(
        self, overrides: Sequence[Specialist]
    ) -> dict[Identity, PlanStore]:
        pairs = self.coverage.pairs
        sources = {
            model.identity(s, t, self.precision): store
            for model, store in (
                (Model.LLAMA, self.llama),
                (Model.AYA, self.aya),
            )
            for s, t in pairs
        }
        seen: set[Identity] = set()
        for item in overrides:
            key = item.model.identity(item.source, item.target, self.precision)
            if key not in sources:
                raise ValueError(
                    f"Unused specialist for {key.model} {key.pair}"
                )
            if key in seen:
                raise ValueError(
                    f"Duplicate specialist for {key.model} {key.pair}"
                )
            seen.add(key)
            sources[key] = item.store
        return sources

    @staticmethod
    def stage(
        key: Identity, origin: PlanStore, dest: PlanStore
    ) -> dict[str, object]:
        previous = origin.path(key)
        target = dest.path(key)
        target.parent.mkdir(exist_ok=True, parents=True)
        copyfile(previous, target)
        plan = dest.resolve(key, torch.device("cpu"))
        layer = plan.layer if isinstance(plan, Prefix) else plan.index
        prefix = plan if isinstance(plan, Prefix) else plan.prefix
        return {
            **asdict(key),
            "method": origin.root.name,
            "layer": prefix.layer if prefix is not None else layer,
            "steps": prefix.steps if prefix is not None else 0,
            "context": prefix.context if prefix is not None else 0.0,
            "transition": prefix is not None and prefix.lead is not None,
            "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
        }

    def build(self, output: Path, overrides: Sequence[Specialist]) -> None:
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        routes = self.routes(overrides)
        output.parent.mkdir(exist_ok=True, parents=True)
        with TemporaryDirectory(dir=output.parent) as temp:
            dest = PlanStore(Path(temp) / "plans")
            manifest = {
                str(dest.path(key).relative_to(dest.root)): self.stage(
                    key, source, dest
                )
                for key, source in routes.items()
            }
            (dest.root / "manifest.json").write_text(
                json.dumps(manifest, indent=2), encoding="utf-8"
            )
            dest.root.rename(output)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--llama", required=True, type=Path)
    parser.add_argument("--aya", required=True, type=Path)
    parser.add_argument("--precision", type=Precision, default=Precision.BF16)
    parser.add_argument(
        "--t3-target", choices=["ja", "de", "ru"], default="ja"
    )
    parser.add_argument(
        "--specialist",
        action="append",
        nargs=4,
        default=[],
        metavar=("MODEL", "SOURCE", "TARGET", "PLANS"),
    )
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--reports", required=True, type=Path)
    args = parser.parse_args()
    with Monitor(args.reports).stage("assemble"):
        assembly = Assembly(
            Coverage(args.t3_target),
            args.precision,
            PlanStore(args.llama),
            PlanStore(args.aya),
        )
        overrides = [
            Specialist(Model(m), s, t, PlanStore(Path(root)))
            for m, s, t, root in args.specialist
        ]
        assembly.build(args.out, overrides)


if __name__ == "__main__":
    main()
