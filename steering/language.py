import argparse
import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import ClassVar, Protocol

from huggingface_hub import hf_hub_download

from clas.languages import REGISTRY, flores_to_code
from evaluate import predict_lang
from steering.competition import Corpus
from steering.monitor import Monitor


class Classifier(Protocol):
    def predict(
        self, text: str, k: int
    ) -> tuple[Iterable[str], Iterable[float]]: ...


@dataclass(frozen=True)
class Detector:
    model: Classifier
    mapping: dict[str, str] = field(default_factory=flores_to_code)
    repository: ClassVar[str] = "facebook/fasttext-language-identification"
    revision: ClassVar[str] = "3af127d4124fc58b75666f3594bb5143b9757e78"

    @classmethod
    def load(cls) -> "Detector":
        import fasttext

        path = hf_hub_download(
            cls.repository, "model.bin", revision=cls.revision
        )
        return cls(fasttext.load_model(path))

    def identify(self, text: str) -> str:
        return predict_lang(self.model, text, self.mapping)


@dataclass(frozen=True)
class LanguageScore:
    model: str
    method: str
    source: str
    target: str
    detected: tuple[str, ...]

    @property
    def hits(self) -> int:
        return self.detected.count(self.target)

    @property
    def lfs(self) -> float:
        return self.hits / len(self.detected)


@dataclass(frozen=True)
class LanguageAudit:
    questions: Corpus
    detector: Detector
    calibration: Corpus | None = None

    def score(self, path: Path) -> LanguageScore:
        data = json.loads(path.read_text(encoding="utf-8"))
        source, target = data["source_language"], data["target_language"]
        if source not in REGISTRY or target not in REGISTRY:
            raise ValueError(f"Unknown language in {path}")
        prompts = self.questions.lines(source)
        rows = data["results"]
        if len(prompts) != len(rows):
            raise ValueError(f"Unexpected answer count in {path}")
        if self.calibration is not None:
            seen = {line.strip() for line in self.calibration.lines(source)}
            if any(prompt.strip() in seen for prompt in prompts):
                raise ValueError(
                    "Calibration and evaluation questions overlap"
                )
        labels: list[str] = []
        for i, (prompt, row) in enumerate(zip(prompts, rows, strict=True)):
            if (row["question_idx"], row["input"], row["original_prompt"]) != (
                i,
                prompt,
                prompt,
            ):
                raise ValueError(
                    f"Question alignment failed in {path} at row {i}"
                )
            if not isinstance(row["output"], str):
                raise TypeError(f"Expected text in {path} at row {i}")
            labels.append(self.detector.identify(row["output"]))
        return LanguageScore(
            data["model"], data["method"], source, target, tuple(labels)
        )

    def write(self, files: list[Path], destination: Path) -> None:
        scores: dict[str, dict[str, object]] = {}
        for path in files:
            result = self.score(path)
            scores[str(path)] = asdict(result) | {
                "hits": result.hits,
                "lfs": result.lfs,
            }
        report = {
            "detector": self.detector.repository,
            "revision": self.detector.revision,
            "scores": scores,
        }
        destination.write_text(json.dumps(report, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--questions-dir", required=True, type=Path)
    parser.add_argument("--calibration-dir", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    calibration = (
        Corpus(args.calibration_dir) if args.calibration_dir else None
    )
    with Monitor(args.out).stage("language_id"):
        audit = LanguageAudit(
            Corpus(args.questions_dir), Detector.load(), calibration
        )
        audit.write(args.files, args.out / "scores.json")


if __name__ == "__main__":
    main()
