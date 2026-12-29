import argparse
import json
from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import cast

import torch
from torch import Tensor
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from steering.competition import Corpus, Model
from steering.decoder import Precision
from steering.departure import ExitModel, Windows
from steering.language import Detector
from steering.meaning import Fidelity
from steering.monitor import Monitor
from steering.outcomes import Vocabulary
from steering.retuning import Split


@dataclass(frozen=True)
class Examples:
    questions: list[str]
    rows: list[tuple[int, str]]

    @classmethod
    def collect(
        cls, panels: list[tuple[Path, list[Path]]], exclude: list[str]
    ) -> "Examples":
        forbidden = {Split.normalized(q) for q in exclude}
        groups: dict[str, int] = {}
        samples: dict[tuple[int, str], None] = {}
        for path, files in panels:
            prompts = [
                Split.normalized(q)
                for q in path.read_text(encoding="utf-8").splitlines()
            ]
            if (
                not files
                or not prompts
                or not all(prompts)
                or forbidden.intersection(prompts)
            ):
                raise ValueError("Missing or overlapping forecast data")
            for file in files:
                answers = json.loads(file.read_text(encoding="utf-8"))
                if not isinstance(answers, list) or not all(
                    isinstance(a, str) for a in answers
                ):
                    raise ValueError("Expected raw answers in question order")
                for q, a in zip(prompts, answers, strict=True):
                    samples[groups.setdefault(q, len(groups)), a] = None
        return cls(list(groups), list(samples))

    def fingerprints(self) -> list[str]:
        return [sha256(q.encode()).hexdigest() for q in self.questions]


@dataclass(frozen=True)
class WindowLabels:
    tokenizer: PreTrainedTokenizerBase
    detector: Detector
    target: str

    def label(self, text: str) -> int | None:
        if (
            sum(c.isalpha() for c in text) < 12
            or Fidelity.repetition(text) > 0.35
        ):
            return None
        language = self.detector.identify(text)
        if (
            self.target == "ja"
            and language == "zh"
            and any("ぁ" <= c <= "ゖ" or "ァ" <= c <= "ヺ" for c in text)
        ):
            return None
        return None if language == "unk" else int(language != self.target)

    def collect(self, examples: Examples) -> Windows:
        rows: list[Tensor] = []
        outcomes: list[int] = []
        groups: list[int] = []
        for index, answer in examples.rows:
            ids = torch.tensor(
                self.tokenizer.encode(answer, add_special_tokens=False),
                dtype=torch.long,
            )
            prefixes, future = Windows.split(ids)
            if not len(future):
                continue
            texts = self.tokenizer.batch_decode(
                future.tolist(),
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
            for x, text in zip(prefixes, texts, strict=True):
                value = self.label(text)
                if value is not None:
                    rows.append(x)
                    outcomes.append(value)
                    groups.append(index)
        if not rows:
            raise ValueError("No classifiable future windows")
        return Windows(
            torch.stack(rows),
            torch.tensor(outcomes, dtype=torch.float32),
            torch.tensor(groups),
        )

    def vocabulary(self, corpus: Corpus, source: str) -> Tensor:
        def encode(lines: list[str]) -> Tensor:
            ids = self.tokenizer(
                lines, add_special_tokens=False, verbose=False
            )["input_ids"]
            return torch.tensor(
                [token for row in ids for token in row], dtype=torch.long
            )

        if source == self.target:
            raise ValueError("Choose different source and target languages")
        alternatives = sorted(
            p.stem
            for p in corpus.folder.glob("*.txt")
            if p.stem not in {source, self.target}
        )
        if not alternatives:
            raise ValueError(
                "Supply other languages for the background distribution"
            )
        src = encode(corpus.lines(source))
        tgt = encode(corpus.lines(self.target))
        background = encode(
            [line for code in alternatives for line in corpus.lines(code)[:64]]
        )
        size = len(self.tokenizer)
        return torch.stack(
            [
                Vocabulary.fit(
                    x, tgt, size, list(self.tokenizer.all_special_ids)
                ).evidence
                for x in (src, background)
            ],
            1,
        )

    @staticmethod
    def report(risk: Tensor, truth: Tensor, prior: float) -> dict[str, float]:
        if (
            risk.shape != truth.shape
            or risk.ndim != 1
            or not 0 <= prior <= 1
            or not ((risk >= 0) & (risk <= 1)).all()
            or not ((truth == 0) | (truth == 1)).all()
        ):
            raise ValueError("Invalid forecast measurements")
        if not len(truth):
            return {"windows": 0}
        return {
            "windows": len(truth),
            "positives": float(truth.sum()),
            "wrong": float(((risk >= 0.5) != truth.bool()).sum()),
            "brier": float((risk - truth).square().mean()),
            "reference": float((truth - prior).square().mean()),
        }

    def audit(
        self, windows: Windows, risk: Tensor, prior: float
    ) -> dict[str, dict[str, float]]:
        truth = windows.exits
        all_windows = self.report(risk, truth, prior)
        if (
            len(windows.prefixes) != len(truth)
            or windows.questions.shape != truth.shape
        ):
            raise ValueError("Unaligned language windows")
        text = self.tokenizer.batch_decode(
            [
                [token for token in row if token >= 0]
                for row in windows.prefixes.tolist()
            ],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        mask = torch.tensor(
            [self.label(t) == 0 for t in text],
            device=truth.device,
            dtype=torch.bool,
        )
        target = self.report(risk[mask], truth[mask], prior)
        for metrics, valid in [
            (all_windows, torch.ones_like(mask)),
            (target, mask),
        ]:
            if not metrics["windows"]:
                continue
            groups = windows.questions[valid]
            metrics["questions"] = len(torch.unique(groups))
            metrics["affected_questions"] = len(
                torch.unique(groups[truth[valid] == 1])
            )
            metrics["detected"] = float(
                ((risk[valid] >= 0.5) & (truth[valid] == 1)).sum()
            )
        return {"all": all_windows, "target_prefix": target}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Model, required=True)
    parser.add_argument("--precision", type=Precision, required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--panel", action="append", nargs="+", type=Path, required=True
    )
    parser.add_argument("--exclude", nargs="+", type=Path, required=True)
    args = parser.parse_args()
    model: Model = args.model
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=False)
    with Monitor(out).stage("training"):
        examples = Examples.collect(
            [(group[0], group[1:]) for group in args.panel],
            [
                q
                for f in args.exclude
                for q in f.read_text(encoding="utf-8").splitlines()
            ],
        )
        load = cast(
            Callable[..., PreTrainedTokenizerBase],
            AutoTokenizer.from_pretrained,
        )
        tokenizer = load(model.value, revision=model.revision)
        sampler = WindowLabels(tokenizer, Detector.load(), args.target)
        table = sampler.vocabulary(Corpus(args.corpus), args.source)
        windows = sampler.collect(examples)
        fitted = ExitModel.fit(table, windows)
        mass = windows.weights(len(table))
        prior = float(mass @ windows.exits.double() / mass.sum())
        data = {
            "model": model.value,
            "revision": model.revision,
            "precision": args.precision.value,
            "source": args.source,
            "target": args.target,
            "questions": examples.fingerprints(),
            "prior": prior,
            "probe": fitted.export(),
        }
        (out / "forecast.json").write_text(
            json.dumps(data, allow_nan=False), encoding="utf-8"
        )
        (out / "run.json").write_text(
            json.dumps(vars(args), default=str), encoding="utf-8"
        )
        print(
            "questions",
            len(examples.questions),
            "windows",
            len(windows.prefixes),
            "prior",
            prior,
        )


if __name__ == "__main__":
    main()
