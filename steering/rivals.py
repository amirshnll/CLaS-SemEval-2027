import argparse
import json
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from math import isfinite
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn.functional import normalize

from steering.baselines import DiffMean
from steering.competition import Corpus, Model
from steering.decoder import Precision, Runtime
from steering.guard import Review
from steering.language import Detector
from steering.meaning import Encoder
from steering.monitor import Monitor
from steering.pooling import ResidualPool
from steering.selection import Evaluator


@dataclass(frozen=True)
class Rival:
    centers: Tensor
    source: int
    target: int
    competitor: int

    def __post_init__(self) -> None:
        ids = {self.source, self.target, self.competitor}
        if (
            len(ids) != 3
            or min(ids) < 0
            or self.centers.ndim != 2
            or max(ids) >= len(self.centers)
            or not torch.isfinite(self.centers).all()
            or self.centers.norm(dim=1).min() == 0
            or torch.pdist(self.centers.float()).min() < 1e-6
        ):
            raise ValueError("Invalid competing language profiles")

    @property
    def direction(self) -> Tensor:
        return normalize(
            self.centers[self.target] - self.centers[self.source], dim=0
        )

    def closest(self, states: Tensor) -> Tensor:
        return (
            normalize(states.float(), dim=-1)
            @ normalize(self.centers.float(), dim=1).T
        ).argmax(-1)

    def validate(self, held: list[Tensor]) -> list[float]:
        if len(held) != len(self.centers) or any(not len(t) for t in held):
            raise ValueError("Supply held out examples for every language")
        scores = [
            float((self.closest(rows) == i).float().mean())
            for i, rows in enumerate(held)
        ]
        if min(scores) < 0.8:
            raise ValueError(f"Unreliable rival classification: {scores}")
        return scores

    def updates(self, states: Tensor, strength: float) -> Tensor:
        if not isfinite(strength) or strength <= 0:
            raise ValueError("Invalid strength")
        base = self.direction
        axis = normalize(
            self.centers[self.target] - self.centers[self.competitor], dim=0
        )
        adjusted = normalize(base + 0.5 * axis, dim=0)
        mask = self.closest(states) == self.competitor
        return strength * torch.where(mask[..., None], adjusted, base)

    @contextmanager
    def apply(self, block: nn.Module, strength: float) -> Iterator[None]:
        def edit(
            module: nn.Module, inputs: tuple[Tensor, ...], output: Tensor
        ) -> Tensor:
            return output + self.updates(output, strength).to(output.dtype)

        with block.register_forward_hook(edit):
            yield


@dataclass(frozen=True)
class RivalAudit:
    source: str
    target: str
    competitor: str

    def transfers(self, before: list[str], after: list[str]) -> dict[str, int]:
        result = dict.fromkeys(
            ("target", "source", "rival", "unknown", "other", "lost_target"), 0
        )
        labels = {
            self.target: "target",
            self.source: "source",
            self.competitor: "rival",
            "unk": "unknown",
        }
        for left, right in zip(before, after, strict=True):
            if left == self.competitor:
                result[labels.get(right, "other")] += 1
            if left == self.target and right != left:
                result["lost_target"] += 1
        return result


@dataclass(frozen=True)
class RivalStudy:
    runtime: Runtime
    reference: DiffMean
    evaluator: Evaluator
    batch: int

    def states(self, sentences: list[str]) -> Tensor:
        rows = []
        layer = self.reference.layer
        for start in range(0, len(sentences), self.batch):
            stop = start + self.batch
            tokens = self.runtime.encode(sentences[start:stop], False)
            rows.append(
                ResidualPool.collect(self.runtime.decoder, tokens, [layer])[
                    layer
                ]
            )
        return torch.cat(rows)

    def fit(self, corpus: Corpus, codes: list[str], root: Path) -> Rival:
        if len(set(codes)) != 4 or self.batch < 1:
            raise ValueError(
                "Choose distinct source, target, rival and control"
            )
        lines = [corpus.lines(c)[:192] for c in codes]
        if any(
            len(group) != 192 or set(group[:128]) & set(group[128:])
            for group in lines
        ):
            raise ValueError(
                "Expected 128 training and 64 held out sentences per language"
            )
        states = [self.states(group) for group in lines]
        centers = torch.stack([group[:128].mean(0) for group in states])
        rival = Rival(centers, 0, 1, 2)
        scores = rival.validate([group[128:] for group in states])
        (root / "probe.json").write_text(
            json.dumps(dict(zip(codes, scores, strict=True))), encoding="utf-8"
        )
        return rival

    def generate(self, prompts: list[str]) -> list[str]:
        answers = []
        for i in range(0, len(prompts), self.batch):
            stop = i + self.batch
            batch = self.runtime.encode(prompts[i:stop])
            answers.extend(
                self.runtime.decode(self.runtime.decoder.generate(batch, 256))
            )
        return answers

    @torch.inference_mode()
    def run(
        self, corpus: Corpus, codes: list[str], prompts: list[str], root: Path
    ) -> None:
        monitor = Monitor(root)
        audit = RivalAudit(*codes[:3])
        with monitor.stage("probe"):
            rival = self.fit(corpus, codes, root)
        with monitor.stage("anchors"):
            reference = self.evaluator.encoder.anchor(self.generate(prompts))
        block = self.runtime.decoder.layer(self.reference.layer).block
        initial: list[str] = []
        for name, candidate in (
            ("fixed", None),
            ("rival", rival),
            ("control", replace(rival, competitor=3)),
        ):
            with monitor.stage(name):
                hook = (
                    self.reference.apply(
                        block, rival.centers[0], rival.centers[1]
                    )
                    if candidate is None
                    else candidate.apply(block, self.reference.strength)
                )
                with hook:
                    answers = self.generate(prompts)
                labels = [self.evaluator.detector.identify(a) for a in answers]
                if not initial:
                    initial = labels
                review = Review(
                    name, tuple(self.evaluator.assess(reference, answers))
                )
                report = {
                    "role": name,
                    "labels": labels,
                    "transfers": audit.transfers(initial, labels),
                    "answers": answers,
                    "metrics": review.report(),
                }
                (root / name / "audit.json").write_text(
                    json.dumps(report, ensure_ascii=False, allow_nan=False),
                    encoding="utf-8",
                )
                print(
                    name,
                    Counter(labels),
                    report["transfers"],
                    review.rate,
                    review.repetition,
                    flush=True,
                )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Model, required=True)
    parser.add_argument("--precision", type=Precision, default=Precision.BF16)
    parser.add_argument("--codes", nargs=4, required=True)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()
    model: Model = args.model
    with Monitor(args.out).stage("setup"):
        device = torch.device("cuda", args.device)
        runtime = Runtime.load(
            model.value, model.revision, args.precision, device
        )
        evaluator = Evaluator(
            Encoder.load(device), Detector.load(), args.codes[1]
        )
        study = RivalStudy(
            runtime, DiffMean.for_model(model), evaluator, args.batch
        )
        settings = vars(args) | {
            "revision": model.revision,
            "reference": asdict(study.reference),
        }
        (args.out / "run.json").write_text(
            json.dumps(settings, default=str), encoding="utf-8"
        )
    study.run(
        Corpus(args.train),
        args.codes,
        Corpus(args.questions).lines(args.codes[0]),
        args.out,
    )


if __name__ == "__main__":
    main()
