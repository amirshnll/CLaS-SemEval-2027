import argparse
import json
from collections.abc import Callable, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import Tensor, nn

from clas.languages import TRACK_LANGS
from steering.competition import Corpus, Model
from steering.decoder import Precision, Runtime, Tokens
from steering.monitor import Monitor
from steering.transition import Transition


class Moments:
    def __init__(self) -> None:
        self.total: Tensor | None = None
        self.positive: Tensor | None = None
        self.count: Tensor | None = None

    def add(self, values: Tensor, mask: Tensor) -> None:
        if values.ndim != 3 or values.shape[:2] != mask.shape:
            raise ValueError("Mask does not match hidden states")
        live = mask.bool().unsqueeze(-1)
        summed = values.masked_fill(~live, 0).sum((0, 1), dtype=torch.float32)
        positive = ((values > 0) & live).sum((0, 1), dtype=torch.int32)
        n = live.sum()
        self.total = summed if self.total is None else self.total + summed
        self.positive = (
            positive if self.positive is None else self.positive + positive
        )
        self.count = n if self.count is None else self.count + n

    @property
    def tokens(self) -> int:
        if self.count is None or int(self.count) < 1:
            raise ValueError("No active tokens")
        return int(self.count)

    @property
    def mean(self) -> Tensor:
        if self.total is None:
            raise ValueError("No values")
        return self.total / self.tokens

    @property
    def rate(self) -> Tensor:
        if self.positive is None:
            raise ValueError("No values")
        return self.positive.float() / self.tokens


@dataclass(frozen=True)
class Profiles:
    codes: tuple[str, ...]
    residual: Tensor
    gates: Tensor
    rates: Tensor
    boundary: Tensor
    counts: tuple[int, ...]

    def __post_init__(self) -> None:
        if (
            len(set(self.codes)) != len(self.codes)
            or len(self.codes) != len(self.counts)
            or not self.counts
            or min(self.counts) < 1
        ):
            raise ValueError("Invalid language inventory")
        if (
            self.residual.ndim != 3
            or self.boundary.ndim != 4
            or self.gates.ndim != 3
            or self.rates.shape != self.gates.shape
            or self.residual.size(0) != len(self.codes)
            or self.gates.shape[:2] != self.residual.shape[:2]
            or self.boundary.shape[:2] != self.residual.shape[:2]
            or self.boundary.size(-1) != self.residual.size(-1)
        ):
            raise ValueError("Incompatible activation shapes")
        if (
            any(
                not t.numel() or not torch.isfinite(t).all()
                for t in (self.residual, self.gates, self.rates, self.boundary)
            )
            or self.rates.min() < 0
            or self.rates.max() > 1
        ):
            raise ValueError("Invalid activation statistics")

    def index(self, code: str) -> int:
        return self.codes.index(code)

    def save(self, path: Path, model: Model, precision: Precision) -> None:
        meta = {
            "model": model.value,
            "revision": model.revision,
            "precision": precision.value,
            "codes": json.dumps(self.codes),
            "counts": json.dumps(self.counts),
        }
        save_file(
            {
                "residual": self.residual,
                "gates": self.gates,
                "rates": self.rates,
                "boundary": self.boundary,
            },
            str(path),
            metadata=meta,
        )

    @classmethod
    def load(
        cls,
        path: Path,
        model: Model,
        precision: Precision,
        device: torch.device,
    ) -> "Profiles":
        reader = cast(Callable[..., safe_open], safe_open)
        with reader(str(path), framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
            if (
                meta.get("model"),
                meta.get("revision"),
                meta.get("precision"),
            ) != (
                model.value,
                model.revision,
                precision.value,
            ):
                raise ValueError("Activation profile identity does not match")
            values = [
                f.get_tensor(key).to(device)
                for key in ("residual", "gates", "rates", "boundary")
            ]
        return cls(
            tuple(json.loads(meta["codes"])),
            values[0],
            values[1],
            values[2],
            values[3],
            tuple(json.loads(meta["counts"])),
        )


@dataclass(frozen=True)
class Survey:
    runtime: Runtime
    corpus: Corpus
    samples: int
    batch: int

    def collect(
        self,
        tokens: Tokens,
        valid: Tensor,
        residual: list[Moments],
        gates: list[Moments],
    ) -> None:
        with ExitStack() as stack:
            for i, stats in enumerate((residual, gates)):
                for index, meter in enumerate(stats):
                    block = self.runtime.decoder.layer(index).block
                    module = (
                        block if i == 0 else block.get_submodule("mlp.act_fn")
                    )

                    def capture(
                        module: nn.Module,
                        inputs: tuple[Tensor, ...],
                        output: Tensor,
                        recorder: Moments = meter,
                    ) -> None:
                        recorder.add(output, valid)

                    stack.enter_context(module.register_forward_hook(capture))
            self.runtime.decoder.logits(tokens)

    @torch.inference_mode()
    def fit(self, codes: Sequence[str], out: Path) -> Profiles:
        if self.batch < 1 or self.samples < 2 or not codes:
            raise ValueError(
                "Choose a positive batch and aligned training sentences"
            )
        layers = list(range(self.runtime.decoder.depth))
        residuals = []
        means = []
        probabilities = []
        positions = []
        counts = []
        terminal = None
        for code in codes:
            with Monitor(out).stage(code):
                lines = self.corpus.lines(code)[: self.samples]
                if len(lines) != self.samples:
                    raise ValueError(f"Too few training sentences for {code}")
                residual = [Moments() for _ in layers]
                gates = [Moments() for _ in layers]
                for start in range(0, len(lines), self.batch):
                    stop = start + self.batch
                    tokens = self.runtime.encode(lines[start:stop], False)
                    valid = tokens.mask.clone()
                    for special in self.runtime.tokenizer.all_special_ids:
                        valid = valid.masked_fill(tokens.ids == special, 0)
                    self.collect(tokens, valid, residual, gates)
                residuals.append(torch.stack([x.mean for x in residual]))
                means.append(torch.stack([x.mean for x in gates]))
                probabilities.append(torch.stack([x.rate for x in gates]))
                counts.append(gates[0].tokens)
                chat = self.runtime.encode(lines[:32])
                width = Transition.width(chat)
                suffix = chat.ids[0, -width:]
                if terminal is not None and not torch.equal(terminal, suffix):
                    raise ValueError(
                        "Different assistant suffixes across languages"
                    )
                terminal = suffix
                states = Transition.collect(
                    self.runtime.decoder, chat, layers, width
                )
                positions.append(torch.stack([states[i] for i in layers]))
                print(code, counts[-1], width, flush=True)
        return Profiles(
            tuple(codes),
            torch.stack(residuals),
            torch.stack(means),
            torch.stack(probabilities),
            torch.stack(positions),
            tuple(counts),
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Model, required=True)
    parser.add_argument("--precision", type=Precision, default=Precision.BF16)
    parser.add_argument("--train-dir", type=Path, default=Path("data/train"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=997)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--codes", nargs="+", default=TRACK_LANGS)
    args = parser.parse_args()
    model: Model = args.model
    with Monitor(args.out).stage("load"):
        runtime = Runtime.load(
            model.value,
            model.revision,
            args.precision,
            torch.device("cuda", args.device),
        )
        (args.out / "run.json").write_text(
            json.dumps(
                vars(args) | {"revision": model.revision},
                default=str,
                indent=2,
            ),
            encoding="utf-8",
        )
    survey = Survey(runtime, Corpus(args.train_dir), args.samples, args.batch)
    profile = survey.fit(args.codes, args.out)
    profile.save(args.out / "profiles.safetensors", model, args.precision)


if __name__ == "__main__":
    main()
