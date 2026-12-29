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

from clas.languages import HIGH, TRACK_LANGS
from steering.competition import Corpus, Model
from steering.decoder import Precision, Runtime
from steering.echo import EchoPairs
from steering.language import Detector
from steering.monitor import Monitor
from steering.response_effect import Observation


@dataclass(frozen=True)
class EchoBank:
    vectors: Tensor
    precision: Precision
    target: str
    excluded: frozenset[str]
    answers: int
    matches: int

    def __post_init__(self) -> None:
        if (
            self.vectors.ndim != 2
            or not self.vectors.numel()
            or not self.vectors.is_floating_point()
            or not self.vectors.isfinite().all()
            or self.target not in TRACK_LANGS
            or not self.excluded
            or self.answers < 1
            or self.matches < self.answers
        ):
            raise ValueError("Invalid activation contrast")

    def check(self, questions: Sequence[str]) -> None:
        if any(Observation.fingerprint(q) in self.excluded for q in questions):
            raise ValueError("Calibration and evaluation overlap")

    def save(self, path: Path) -> None:
        meta = {
            "model": Model.LLAMA.value,
            "revision": Model.LLAMA.revision,
            "precision": self.precision.value,
            "target": self.target,
            "excluded": json.dumps(sorted(self.excluded)),
            "answers": str(self.answers),
            "matches": str(self.matches),
        }
        save_file(
            {"vectors": self.vectors.contiguous()}, str(path), metadata=meta
        )

    @classmethod
    def load(
        cls, path: Path, precision: Precision, device: torch.device
    ) -> "EchoBank":
        reader = cast(Callable[..., safe_open], safe_open)
        with reader(str(path), framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
            if (
                meta.get("model"),
                meta.get("revision"),
                meta.get("precision"),
            ) != (
                Model.LLAMA.value,
                Model.LLAMA.revision,
                precision.value,
            ):
                raise ValueError("Wrong contrast model or precision")
            return cls(
                f.get_tensor("vectors").to(device),
                precision,
                meta["target"],
                frozenset(json.loads(meta["excluded"])),
                int(meta["answers"]),
                int(meta["matches"]),
            )


@dataclass(frozen=True)
class Sample:
    tokens: list[int]
    pairs: EchoPairs


@dataclass(frozen=True)
class EchoTraining:
    runtime: Runtime
    detector: Detector
    precision: Precision
    target: str

    def samples(
        self,
        folder: Path,
        corpus: Corpus,
        source: str,
        count: int,
        seen: set[str],
        held: frozenset[str] = frozenset(),
    ) -> list[Sample]:
        doc = json.loads(
            (folder / f"{source}_to_{self.target}.json").read_text(
                encoding="utf-8"
            )
        )
        if (doc["model"], doc["source_language"], doc["target_language"]) != (
            Model.LLAMA.value,
            source,
            self.target,
        ):
            raise ValueError("Unexpected calibration file")
        questions = corpus.lines(source)[:count]
        rows = doc["results"][:count]
        if len(questions) != count or len(rows) != count:
            raise ValueError("Insufficient calibration outputs")
        result = []
        for i, (q, row) in enumerate(zip(questions, rows, strict=True)):
            if (row["question_idx"], row["input"], row["original_prompt"]) != (
                i,
                q,
                q,
            ):
                raise ValueError("Question alignment changed")
            if Observation.fingerprint(q) in held:
                continue
            seen.add(Observation.fingerprint(q))
            if self.detector.identify(row["output"]) != self.target:
                continue
            ids = self.runtime.tokenizer.encode(
                row["output"], add_special_tokens=False
            )[:1024]
            pairs = EchoPairs.match(ids)
            if pairs.mass >= 16:
                result.append(Sample(ids, pairs))
        return result

    @torch.inference_mode()
    def features(self, samples: list[Sample]) -> Tensor:
        decoder = self.runtime.decoder
        size = max(len(s.tokens) for s in samples)
        padded = [
            s.tokens + [decoder.pad] * (size - len(s.tokens)) for s in samples
        ]
        tokens = torch.tensor(padded, device=self.runtime.device)
        weights = EchoPairs.weights(
            [s.pairs for s in samples],
            [0] * len(samples),
            size,
            self.runtime.device,
        )
        values: list[Tensor] = []

        def collect(
            module: nn.Module, inputs: tuple[Tensor, ...], output: Tensor
        ) -> None:
            values.append(EchoPairs.reduce(output, weights))

        with ExitStack() as stack:
            for index in range(decoder.depth):
                stack.enter_context(
                    decoder.layer(index).block.register_forward_hook(collect)
                )
            decoder.model(input_ids=tokens, use_cache=False, logits_to_keep=1)
        return torch.stack(values, dim=1).cpu()

    def fit(
        self,
        folder: Path,
        corpus: Corpus,
        sources: Sequence[str],
        count: int,
        *,
        batch: int,
        held: frozenset[str] = frozenset(),
    ) -> EchoBank:
        if (
            min(count, batch) < 1
            or len(sources) != len(set(sources))
            or self.target in sources
        ):
            raise ValueError("Invalid calibration selection")
        seen: set[str] = set()
        samples = [
            s
            for source in sources
            for s in self.samples(folder, corpus, source, count, seen, held)
        ]
        if not samples:
            raise ValueError("No matching contrast samples")
        samples.sort(key=lambda s: len(s.tokens))
        values = []
        for i in range(0, len(samples), batch):
            stop = i + batch
            values.append(self.features(samples[i:stop]))
        return EchoBank(
            torch.cat(values).mean(0),
            self.precision,
            self.target,
            frozenset(seen),
            len(samples),
            sum(s.pairs.mass for s in samples),
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--answers", type=Path, required=True)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--target", default="sw", choices=TRACK_LANGS)
    parser.add_argument("--precision", type=Precision, default=Precision.BF16)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--batch", type=int, default=6)
    args = parser.parse_args()
    with Monitor(args.out).stage("fit"):
        model = Model.LLAMA
        runtime = Runtime.load(
            model.value,
            model.revision,
            args.precision,
            torch.device("cuda", args.device),
        )
        trainer = EchoTraining(
            runtime, Detector.load(), args.precision, args.target
        )
        sources = [s for s in HIGH if s != args.target]
        bank = trainer.fit(
            args.answers,
            Corpus(args.questions),
            sources,
            args.count,
            batch=args.batch,
        )
        bank.save(args.out / "echo.safetensors")


if __name__ == "__main__":
    main()
