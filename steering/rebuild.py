import argparse
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import tarfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlretrieve

from huggingface_hub import hf_hub_download

from clas.languages import CLAS_CODE_OVERRIDES, REGISTRY, TRACK_LANGS
from steering.competition import Model

ROOT = Path(__file__).resolve().parents[1]
FLORES_URL = "https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz"
FLORES_SHA256 = (
    "b8b0b76783024b85797e5cc75064eb83fc5288b41e9654dabc7be6ae944011f6"
)
BENCH_REVISION = "c510310cda1acea0d54b16583f3cb60f383209a7"


@dataclass(frozen=True)
class Inputs:
    root: Path

    def write(
        self, split: str, code: str, lines: list[str], count: int
    ) -> None:
        if len(lines) != count or any(
            not line.strip() or "\n" in line for line in lines
        ):
            raise ValueError(f"Unexpected data in {split}/{code}")
        folder = self.root / split
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{code}.txt").write_text(
            "\n".join(lines) + "\n", encoding="utf-8"
        )

    def prompts(self) -> None:
        file = Path(__file__).with_name("calibration_inputs.json")
        groups: dict[str, dict[str, list[str]]] = json.loads(
            file.read_text(encoding="utf-8")
        )
        for split, count, languages in (
            ("calibration", 8, ["en", "de"]),
            ("selection", 12, ["en", "de"]),
            ("guard", 24, ["en"]),
            ("probes", 4, TRACK_LANGS),
            ("confirmation", 4, TRACK_LANGS),
        ):
            for code in languages:
                self.write(split, code, groups[split][code], count)

    def extract(self, path: Path) -> None:
        with path.open("rb") as file:
            if (
                hashlib.file_digest(file, "sha256").hexdigest()
                != FLORES_SHA256
            ):
                raise ValueError("Unexpected FLORES archive checksum")
        with tarfile.open(path) as archive:
            for code in TRACK_LANGS:
                name = REGISTRY[code].flores
                member = archive.extractfile(
                    f"./flores200_dataset/dev/{name}.dev"
                )
                if member is None:
                    raise ValueError(f"Missing FLORES data for {code}")
                with member:
                    lines = member.read().decode("utf-8").splitlines()
                self.write("train", code, lines, 997)

    def validation(self) -> None:
        from pyarrow import parquet

        for code in TRACK_LANGS:
            key = CLAS_CODE_OVERRIDES.get(code, code)
            path = hf_hub_download(
                "DGurgurov/CLaS-Bench",
                f"{key}/train-00000-of-00001.parquet",
                repo_type="dataset",
                revision=BENCH_REVISION,
            )
            table = parquet.read_table(
                path, columns=["question_id", "question"]
            )
            by_id: dict[int, str] = {
                r["question_id"]: r["question"] for r in table.to_pylist()
            }
            if table.num_rows != 70 or set(by_id) != set(range(1, 71)):
                raise ValueError(f"Misaligned CLaS questions for {code}")
            self.write(
                "validation", code, [by_id[i] for i in sorted(by_id)], 70
            )

    def fetch(self) -> None:
        self.prompts()
        archive = self.root / "flores.tar.gz"
        urlretrieve(FLORES_URL, archive)
        self.extract(archive)
        self.validation()


@dataclass(frozen=True)
class Recipe:
    work: Path
    out: Path
    device: int

    def stages(self) -> Iterator[str]:
        models = {"llama": Model.LLAMA.value, "aya": Model.AYA.value}
        device = f"--device {self.device}"
        selection = (
            "--calibration-dir data/calibration --selection-dir data/selection"
        )
        for name, model in models.items():
            opts = f"--model {model} --precision fp16 {device}"
            layers = "10 16 18 22" if name == "llama" else "10 13 16 21"
            yield (
                f"steering.moments {opts} --batch 16 "
                f"--samples 997 --out {name}/profiles"
            )
            yield (
                f"steering.coverage {opts} --reports "
                f"{name}/coverage --plans {name}/base "
                f"{selection} --layers {layers}"
            )
            yield (
                f"steering.transfer {opts} --base "
                f"{name}/base --plans {name}/transfer "
                f"--reports {name}/transfer_logs --probes "
                "data/probes --layers 10 16 --batch 56"
            )
        for target in ("ja", "fa"):
            yield (
                f"steering.onset --model {models['llama']} "
                f"--precision fp16 {device} "
                f"--source en --targets {target} "
                f"--reports llama/onset_{target} "
                "--plans llama/specialists "
                f"{selection} --guard-dir data/guard "
                "--layers 8 10 12 16 18 22 25"
            )
        aya = (
            f"--model {models['aya']} --precision "
            f"fp16 {device} --source en --questions 8"
        )
        yield (
            f"steering prepare {aya} --track t3 "
            "--target ja --reports aya/japanese "
            f"--plans aya/specialists {selection} --samples 64 --horizon 10 "
            "--layers 10 13 16 19 22 25 --batch 8"
        )
        yield (
            f"steering prepare {aya} --track t2 "
            "--target fa --reports aya/persian "
            "--plans aya/specialists --calibration-dir "
            "data/calibration --samples 16 "
            "--horizon 12 --layers 9 15 21 25 29 32 --batch 2"
        )
        specialists = " ".join(
            f"--specialist {model} en {target} {name}/specialists"
            for name, model in models.items()
            for target in ("fa", "ja")
        )
        yield (
            "steering.assemble --precision fp16 "
            "--llama llama/transfer --aya aya/transfer "
            f"{specialists} --out plans --reports assembly"
        )
        for name, model in models.items():
            opts = f"--model {model} --precision fp16"
            profiles = f"--profiles {name}/profiles/profiles.safetensors"
            routes = f"--routes {name}/routing/routes.json"
            questions = "--questions-dir data/validation"
            answers = f"--answers {name}/answers"
            scores = f"--scores {name}/scores.json"
            yield (
                f"steering.routing {opts} {device} "
                f"{profiles} --plans plans --batch 48 "
                "--screen data/probes --confirm "
                f"data/confirmation --out {name}/routing"
            )
            yield (
                f"steering.campaign {opts} {device} "
                f"--track all --method routed {profiles} "
                f"{routes} {questions} --plans plans --batch 35 --limit 1024 "
                f"--out {name}/answers --reports {name}/campaign"
            )
            yield (
                f"steering.suite --model {model} {device} "
                f"--track all {questions} {answers} "
                "--batch 28 --budget 21200 --cache "
                f"ledger --out {name}/judging"
            )
            yield (
                f"steering.deployment {opts} {profiles} "
                f"{routes} --probes data/probes "
                f"{scores} {answers} --count 40 --out {name}/bundle"
            )
            yield (
                f"steering.expansion {opts} --device cuda:{self.device} "
                f"--folder {name}/bundle --out {name}/expanded"
            )
            yield (
                f"steering.fit_release --model {model} "
                f"{device} --bundle {name}/expanded "
                f"{scores} {answers} --questions "
                f"data/validation --out components/{name} "
                f"--reports {name}/calibration"
            )

    def run(self, dry_run: bool = False) -> None:
        if self.device < 0:
            raise ValueError("Select a nonnegative GPU index")
        if not dry_run:
            if self.out.exists():
                raise FileExistsError(
                    f"Choose a new --out directory: {self.out}"
                )
            self.work.mkdir(parents=True, exist_ok=False)
            shutil.copyfile(
                ROOT / "contrasts.tsv", self.work / "contrasts.tsv"
            )
            Inputs(self.work / "data").fetch()
        env = os.environ | {"PYTHONPATH": str(ROOT)}
        for stage in self.stages():
            args = shlex.split(stage)
            command = [sys.executable, "-u", "-m", *args]
            print(shlex.join(command), flush=True)
            if dry_run:
                continue
            subprocess.run(command, cwd=self.work, env=env, check=True)
            if args[0] == "steering.suite":
                folder = self.work / args[args.index("--out") + 1]
                (score,) = folder.glob("*/scores.json")
                shutil.copyfile(score, folder.parent / "scores.json")
        if not dry_run:
            shutil.copytree(self.work / "components", self.out)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", type=Path, default=Path("reports/rebuild"))
    parser.add_argument("--out", type=Path, default=Path("components"))
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    Recipe(args.work, args.out, args.device).run(args.dry_run)


if __name__ == "__main__":
    main()
