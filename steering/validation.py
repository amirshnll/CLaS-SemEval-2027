import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter, time_ns
from typing import ClassVar

import torch

from steering.competition import Corpus, Model, Submission, Track
from steering.decoder import Precision, Runtime
from steering.deployment import METHOD
from steering.judge import Judge
from steering.meaning import Fidelity
from steering.monitor import Monitor
from steering.portfolio import Prompt
from steering.quality import Ballot, Quality
from steering.submission import System

Key = tuple[str, str, int]


@dataclass(frozen=True)
class Evaluation:
    stages: ClassVar[tuple[str, ...]] = (
        "sample",
        "remaining",
        "fold0",
        "fold1",
        "fold2",
        "fold3",
    )
    tracks: ClassVar[tuple[Track, ...]] = (
        Track("t1"),
        Track("t2"),
        Track("t3", "ja"),
        Track("t3", "de"),
        Track("t3", "ru"),
    )

    @classmethod
    def pairs(cls) -> dict[tuple[str, str], Track]:
        result: dict[tuple[str, str], Track] = {}
        for track in cls.tracks:
            for pair in track.pairs():
                result.setdefault(pair, track)
        return result

    @classmethod
    def keys(cls, stage: str) -> list[Key]:
        if stage not in cls.stages:
            raise ValueError("Unknown validation group")
        items: list[Key] = []
        for j, (s, t) in enumerate(cls.pairs()):
            offset = j * 7 % 30
            if stage == "sample":
                ids = [40 + offset]
            elif stage == "remaining":
                ids = [40 + (i + offset) % 30 for i in range(1, 30)]
            else:
                start = int(stage[-1]) * 10
                ids = list(range(start, start + 10))
            items.extend((s, t, i) for i in ids)
        return items


@dataclass(frozen=True)
class Validation:
    model: Model
    corpus: Corpus
    root: Path
    device: torch.device
    batch: int

    @staticmethod
    def save(path: Path, value: object) -> None:
        temp = path.with_suffix(".tmp")
        temp.write_text(
            json.dumps(value, ensure_ascii=False, allow_nan=False),
            encoding="utf-8",
        )
        temp.replace(path)

    def inputs(self, stage: str) -> dict[Key, Prompt]:
        questions = {
            s: self.corpus.lines(s)
            for s in {src for src, _ in Evaluation.pairs()}
        }
        if any(len(q) != 70 for q in questions.values()):
            raise ValueError("Expected 70 validation questions")
        return {
            (s, t, i): Prompt(s, t, questions[s][i])
            for s, t, i in Evaluation.keys(stage)
        }

    def generate(self, stage: str, monitor: Monitor) -> None:
        folder = self.root / stage
        inputs = self.inputs(stage)
        keys = list(inputs)
        with monitor.stage("setup"):
            system = System.load(self.model, Precision.FP16, self.device)
            det = system.main.detector
        for start in range(0, len(keys), self.batch):
            path = folder / f"batch{start:05}.json"
            stop = start + self.batch
            batch = keys[start:stop]
            if path.exists():
                existing = json.loads(path.read_text())
                if [tuple(r["key"]) for r in existing] != batch or any(
                    r["input"] != inputs[k].text
                    for r, k in zip(existing, batch, strict=True)
                ):
                    raise ValueError("The resume batch does not match")
                continue
            with monitor.stage(path.stem):
                begin = perf_counter()
                answers = system.answer([inputs[k] for k in batch])
                rows = [
                    {
                        "key": k,
                        "input": inputs[k].text,
                        "output": a,
                        "detected": det.identify(a),
                        "repetition": Fidelity.repetition(a),
                    }
                    for k, a in zip(batch, answers, strict=True)
                ]
                self.save(path, rows)
                print(
                    stage,
                    start + len(batch),
                    len(keys),
                    round(perf_counter() - begin, 2),
                    torch.cuda.max_memory_allocated() // 1000000,
                    flush=True,
                )

    def grade(self, stage: str, monitor: Monitor) -> None:
        groups = [stage] if stage != "summary" else list(Evaluation.stages)
        with monitor.stage("setup"):
            if stage != "summary":
                judge = Judge(
                    Runtime.load(
                        Judge.repository,
                        Judge.revision,
                        Precision.FP16,
                        self.device,
                    ),
                    28,
                    21200,
                )
            pairs = Evaluation.pairs()
            grades: dict[Key, Ballot] = {}
            outputs: dict[Key, tuple[str, str]] = {}
        for group in groups:
            inputs = self.inputs(group)
            folder = self.root / group
            for path in sorted(folder.glob("batch*.json")):
                rows = json.loads(path.read_text())
                ledger = path.with_suffix(".jsonl")
                if not ledger.exists():
                    if stage == "summary":
                        raise ValueError("Missing validation grades")
                    with monitor.stage(path.stem):
                        files = []
                        for j, r in enumerate(rows):
                            s, t, i = r["key"]
                            f = monitor.folder / path.stem / str(j)
                            Submission(
                                f, pairs[s, t], self.model.value, METHOD
                            ).write(s, t, [r["input"]], [r["output"]])
                            files.append(f / f"{s}_to_{t}.json")
                        temp = monitor.folder / path.stem / "judge.jsonl"
                        judge.run(files, temp)
                        temp.replace(ledger)
                records = [
                    json.loads(line)
                    for line in ledger.read_text().splitlines()
                ]
                values = {
                    (r["index"], r["metric"]): r["value"] for r in records
                }
                if len(records) != len(values) or len(values) != 2 * len(rows):
                    raise ValueError("Incomplete judge output")
                for j, r in enumerate(rows):
                    s, t, i = r["key"]
                    key = (s, t, i)
                    if key in grades or inputs[key].text != r["input"]:
                        raise ValueError("Invalid question alignment")
                    grades[key] = Ballot(
                        r["detected"] == t, values[j, "or"], values[j, "lq"]
                    )
                    outputs[key] = (r["input"], r["output"])
            if not set(inputs).issubset(grades):
                raise ValueError("Missing validation answers")
        by_pair: dict[tuple[str, str], list[Ballot]] = {
            pair: [] for pair in pairs
        }
        for (src, tgt, _), vote in grades.items():
            by_pair[src, tgt].append(vote)
        results = {}
        for track in Evaluation.tracks:
            targets = track.pairs()
            pair_votes = [by_pair[pair] for pair in targets]
            label = (
                track.name if track.name != "t3" else "t3-" + track.destination
            )
            results[label] = {
                "n": sum(map(len, pair_votes)),
                "scores": asdict(Quality.macro(pair_votes)),
            }
            if stage == "summary":
                book = Submission(
                    self.root / "outputs" / label,
                    track,
                    self.model.value,
                    METHOD,
                )
                for s, t in targets:
                    questions, answers = zip(
                        *(outputs[s, t, i] for i in range(70)), strict=True
                    )
                    book.write(s, t, list(questions), list(answers))
        self.save(self.root / stage / "scores.json", results)
        print(results, flush=True)

    def run(self, stage: str, action: str) -> None:
        (self.root / stage).mkdir(exist_ok=True, parents=True)
        monitor = Monitor(
            self.root / "performance" / f"{stage}-{action}-{time_ns()}",
            interval=5,
        )
        if action == "generate":
            self.generate(stage, monitor)
        else:
            self.grade(stage, monitor)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model", required=True, type=Model, choices=[Model.LLAMA, Model.AYA]
    )
    parser.add_argument("--questions-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--stage", required=True, choices=(*Evaluation.stages, "summary")
    )
    parser.add_argument(
        "--action", required=True, choices=["generate", "grade"]
    )
    parser.add_argument("--batch", type=int, default=40)
    args = parser.parse_args()
    Validation(
        args.model,
        Corpus(args.questions_dir),
        args.out,
        torch.device("cuda", 0),
        args.batch,
    ).run(args.stage, args.action)


if __name__ == "__main__":
    main()
