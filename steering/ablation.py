import argparse
import hashlib
import json
import tarfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from random import Random
from typing import cast

import torch
from torch import Tensor
from torch.nn.functional import cross_entropy
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from clas.languages import REGISTRY, TRACK_LANGS
from steering.artifacts import Directions
from steering.channels import Atlas, Channel
from steering.competition import Model
from steering.decoder import Precision, Runtime, Tokens
from steering.monitor import Monitor
from steering.rebuild import FLORES_SHA256


@dataclass(frozen=True)
class AlignedSentences:
    indices: list[int]
    texts: dict[str, list[str]]

    @staticmethod
    def lines(archive: tarfile.TarFile, code: str, split: str) -> list[str]:
        name = REGISTRY[code].flores
        stream = archive.extractfile(
            f"./flores200_dataset/{split}/{name}.{split}"
        )
        if stream is None:
            raise ValueError(f"Missing {split} data for {code}")
        with stream:
            return stream.read().decode("utf-8").splitlines()

    @classmethod
    def read(cls, source: Path) -> "AlignedSentences":
        with source.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != FLORES_SHA256:
                raise ValueError("Unexpected FLORES checksum")
        ids = Random(92173).sample(range(1012), 96)
        valid = set(ids)
        pool = {}
        with tarfile.open(source) as archive:
            for code in TRACK_LANGS:
                lines = cls.lines(archive, code, "devtest")
                seen = set(cls.lines(archive, code, "dev"))
                valid.difference_update(i for i in ids if lines[i] in seen)
                pool[code] = lines
        for model in (Model.LLAMA, Model.AYA):
            load = cast(
                Callable[..., PreTrainedTokenizerBase],
                AutoTokenizer.from_pretrained,
            )
            tokenizer = load(model.value, revision=model.revision)
            for texts in pool.values():
                rows = tokenizer(
                    [texts[i] for i in ids], add_special_tokens=False
                )["input_ids"]
                valid.difference_update(
                    i
                    for i, seq in zip(ids, rows, strict=True)
                    if len(seq) < 16
                    or set(seq[:32]).intersection(tokenizer.all_special_ids)
                )
        chosen = [i for i in ids if i in valid][:24]
        if len(chosen) != 24:
            raise ValueError("Too few unseen parallel sentences")
        return cls(
            chosen,
            {c: [lines[i] for i in chosen] for c, lines in pool.items()},
        )


@dataclass(frozen=True)
class PredictionWindow:
    inputs: Tokens
    labels: Tensor

    @classmethod
    def build(
        cls,
        rows: list[list[int]],
        device: torch.device,
        pad: int,
        width: int = 8,
        limit: int = 32,
    ) -> "PredictionWindow":
        if not rows or not 0 < width < limit or min(map(len, rows)) <= width:
            raise ValueError("Insufficient context")
        n = min(limit, max(map(len, rows)))
        ids = torch.tensor(
            [[pad] * max(0, n - len(row)) + row[:n] for row in rows],
            device=device,
        )
        mask = torch.tensor(
            [
                [0] * max(0, n - len(row)) + [1] * min(n, len(row))
                for row in rows
            ],
            device=device,
        )
        return cls(Tokens(ids[:, :-1], mask[:, :-1]), ids[:, -width:])

    def loss(self, logits: Tensor) -> Tensor:
        return cross_entropy(
            logits.float().transpose(1, 2), self.labels, reduction="none"
        ).mean(1)

    def evaluate(self, runtime: Runtime) -> Tensor:
        positions = (self.inputs.mask.cumsum(-1) - 1).clamp_min(0)
        out = runtime.decoder.model(
            input_ids=self.inputs.ids,
            attention_mask=self.inputs.mask,
            position_ids=positions,
            use_cache=False,
            logits_to_keep=self.labels.shape[1],
        )
        return self.loss(out.logits)


@dataclass(frozen=True)
class MaskStudy:
    atlas: Atlas
    width: int

    def peak(self, code: str) -> int:
        selected = self.atlas.channels[code]
        return max(
            sorted({c.layer for c in selected}),
            key=lambda i: sum(c.score for c in selected if c.layer == i),
        )

    def masks(self, code: str) -> dict[str, tuple[Channel, ...]]:
        depth = self.peak(code)

        def local(items: tuple[Channel, ...]) -> tuple[Channel, ...]:
            return tuple(c for c in items if c.layer == depth)

        selected = self.atlas.channels[code]
        masks = {"all": selected, "peak": local(selected)}
        for i in range(3):
            controls = self.atlas.controls(code, self.width, 789 + i)
            masks[f"r{i}"] = controls
            masks[f"p{i}"] = local(controls)
        return masks

    @torch.inference_mode()
    def probe(
        self, runtime: Runtime, code: str, texts: list[str]
    ) -> dict[str, object]:
        batch = runtime.tokenizer(texts, add_special_tokens=False)["input_ids"]
        window = PredictionWindow.build(
            batch, runtime.device, runtime.decoder.pad
        )
        losses = {"base": window.evaluate(runtime)}
        masks = self.masks(code)
        for label, channels in masks.items():
            with self.atlas.ablate(runtime.decoder, code, controls=channels):
                losses[label] = window.evaluate(runtime)
        return {
            "layer": self.peak(code),
            "n": len(masks["peak"]),
            **{k: v.tolist() for k, v in losses.items()},
        }


@dataclass(frozen=True)
class Ablation:
    model: Model
    archive: Path
    out: Path
    precision: Precision
    device: torch.device

    def run(self) -> None:
        self.out.mkdir(parents=True, exist_ok=False)
        monitor = Monitor(self.out)
        with monitor.stage("setup"):
            examples = AlignedSentences.read(self.archive)
            (self.out / "ids.json").write_text(json.dumps(examples.indices))
            folder = (
                Path(__file__).resolve().parents[1]
                / "components"
                / self.model.name.lower()
            )
            directions = Directions.load(
                folder / "directions.safetensors",
                self.model,
                torch.device("cpu"),
            )
            study = MaskStudy(
                directions.atlas, directions.profiles.rates.size(-1)
            )
            runtime = Runtime.load(
                self.model.value,
                self.model.revision,
                self.precision,
                self.device,
            )
        for code, texts in examples.texts.items():
            with monitor.stage(code):
                result = study.probe(runtime, code, texts)
                (self.out / f"{code}.json").write_text(
                    json.dumps(result, allow_nan=False)
                )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model", type=Model, choices=[Model.LLAMA, Model.AYA], required=True
    )
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--precision",
        type=Precision,
        choices=list(Precision),
        default=Precision.BF16,
    )
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    Ablation(
        args.model,
        args.archive,
        args.out,
        args.precision,
        torch.device("cuda", args.device),
    ).run()


if __name__ == "__main__":
    main()
