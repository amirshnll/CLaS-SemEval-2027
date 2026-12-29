import json
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import cast

from clas.languages import T3_TARGETS, pairs
from steering.store import Identity


class Model(StrEnum):
    LLAMA = "meta-llama/Llama-3.1-8B-Instruct"
    AYA = "CohereLabs/tiny-aya-global"
    SMOKE = "HuggingFaceTB/SmolLM2-135M-Instruct"
    QWEN = "Qwen/Qwen2.5-0.5B-Instruct"

    @property
    def revision(self) -> str:
        return {
            Model.LLAMA: "0e9e39f249a16976918f6564b8830bc894c89659",
            Model.AYA: "4694bd755a1e47bc65376ea9bc8d822d6911f4c1",
            Model.SMOKE: "12fd25f77366fa6b3b4b768ec3050bf629380bac",
            Model.QWEN: "7ae557604adf67be50417f59c2c2f167def9a775",
        }[self]

    def identity(self, source: str, target: str, precision: str) -> Identity:
        return Identity(self.value, self.revision, source, target, precision)


@dataclass(frozen=True)
class Track:
    name: str
    destination: str = "ja"

    def pairs(self) -> list[tuple[str, str]]:
        if (
            self.name not in {"t1", "t2", "t3"}
            or self.destination not in T3_TARGETS
        ):
            raise ValueError("Invalid track or T3 target")
        return cast(list[tuple[str, str]], pairs(self.name, self.destination))

    def partition(self, index: int, count: int) -> list[tuple[str, str]]:
        if not 0 <= index < count:
            raise ValueError("Invalid partition")
        return self.pairs()[index::count]


@dataclass(frozen=True)
class Corpus:
    folder: Path

    def lines(self, code: str) -> list[str]:
        path = self.folder / f"{code}.txt"
        lines = path.read_text(encoding="utf-8").splitlines()
        if not lines or any(not line.strip() for line in lines):
            raise ValueError(f"Empty input in {path}")
        return lines

    def parallel(
        self, source: str, target: str, count: int
    ) -> tuple[list[str], list[str]]:
        left, right = self.lines(source), self.lines(target)
        if len(left) != len(right) or not 1 <= count <= len(left):
            raise ValueError("Expected enough aligned training sentences")
        return left[:count], right[:count]


@dataclass(frozen=True)
class Submission:
    folder: Path
    track: Track
    model: str
    method: str

    def write(
        self,
        source: str,
        target: str,
        questions: list[str],
        outputs: list[str],
    ) -> None:
        results = [
            {"question_idx": i, "input": q, "output": a, "original_prompt": q}
            for i, (q, a) in enumerate(zip(questions, outputs, strict=True))
        ]
        document = {
            "source_language": source,
            "target_language": target,
            "model": self.model,
            "method": self.method,
            "track": self.track.name,
            "results": results,
        }
        self.folder.mkdir(parents=True, exist_ok=True)
        path = self.folder / f"{source}_to_{target}.json"
        path.write_text(
            json.dumps(document, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
