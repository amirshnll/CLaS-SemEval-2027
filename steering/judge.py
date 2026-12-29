import argparse
import json
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import ClassVar

import torch

from clas.languages import get
from evaluate import JUDGE_USER, JUDGES, parse_rating
from steering.decoder import Precision, Runtime, Tokens
from steering.monitor import Monitor


@dataclass(frozen=True)
class Review:
    index: int
    metric: str
    messages: list[dict[str, str]]

    @classmethod
    def combine(cls, paths: Sequence[Path]) -> list["Review"]:
        if not paths or len(paths) != len(set(paths)):
            raise ValueError("Expected distinct answer files")
        tasks: list[Review] = []
        offset = 0
        for path in paths:
            items = cls.read(path)
            tasks.extend(
                replace(item, index=offset + item.index) for item in items
            )
            offset += items[-1].index + 1
        return tasks

    @classmethod
    def read(cls, path: Path) -> list["Review"]:
        data = json.loads(path.read_text(encoding="utf-8"))
        src, tgt = (
            get(data["source_language"]).name,
            get(data["target_language"]).name,
        )
        items = []
        for i, row in enumerate(data["results"]):
            if (
                row["question_idx"] != i
                or row["input"] != row["original_prompt"]
            ):
                raise ValueError(f"Unexpected question at {i}")
            user = JUDGE_USER.format(
                source=src,
                target=tgt,
                question=row["original_prompt"],
                response=row["output"],
            )
            for key, template in JUDGES.items():
                system = template.format(source=src, target=tgt)
                items.append(
                    cls(
                        i,
                        key,
                        [
                            {"role": "system", "content": system},
                            {"role": "user", "content": user},
                        ],
                    )
                )
        if not items:
            raise ValueError("Missing answers")
        return items


@dataclass(frozen=True)
class Rating:
    text: str
    value: int | None

    @classmethod
    def read(cls, text: str) -> "Rating":
        value = parse_rating(text)
        return cls(text, int(value) if value is not None else None)


class Batch:
    @staticmethod
    def partition(
        lengths: Sequence[int], size: int, budget: int
    ) -> Iterator[list[int]]:
        if (
            size < 1
            or not lengths
            or not 0 < min(lengths) <= max(lengths) <= budget
        ):
            raise ValueError("Invalid batch size or sequence lengths")
        batch: list[int] = []
        for index in sorted(range(len(lengths)), key=lambda i: lengths[i]):
            if (
                len(batch) == size
                or (len(batch) + 1) * lengths[index] > budget
            ):
                yield batch
                batch = []
            batch.append(index)
        if batch:
            yield batch


@dataclass(frozen=True)
class Judge:
    runtime: Runtime
    batch: int
    budget: int
    repository: ClassVar[str] = "Qwen/Qwen3-8B"
    revision: ClassVar[str] = "b968826d9c46dd6066d109eabc6255188de91218"

    def run(self, path: Path | Sequence[Path], out: Path) -> None:
        jobs = (
            Review.read(path)
            if isinstance(path, Path)
            else Review.combine(path)
        )
        tokenizer = self.runtime.tokenizer
        prompts = [
            str(
                tokenizer.apply_chat_template(
                    job.messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            )
            for job in jobs
        ]
        lengths = [
            len(ids)
            for ids in tokenizer(prompts, add_special_tokens=False)[
                "input_ids"
            ]
        ]
        count = 0
        with out.open("x", encoding="utf-8") as file:
            for group in Batch.partition(lengths, self.batch, self.budget):
                data = tokenizer(
                    [prompts[i] for i in group],
                    padding=True,
                    add_special_tokens=False,
                    return_tensors="pt",
                ).to(self.runtime.device)
                tokens = Tokens(data["input_ids"], data["attention_mask"])
                ids = self.runtime.decoder.generate(tokens, 512)
                answers = self.runtime.decode(ids)
                for i, text in zip(group, answers, strict=True):
                    job = jobs[i]
                    record = {
                        "index": job.index,
                        "metric": job.metric,
                        **asdict(Rating.read(text)),
                    }
                    file.write(json.dumps(record, ensure_ascii=False) + "\n")
                file.flush()
                count += len(group)
                print(
                    path if isinstance(path, Path) else out,
                    count,
                    len(jobs),
                    flush=True,
                )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("files", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--budget", type=int, default=18000)
    args = parser.parse_args()
    monitor = Monitor(args.out)
    with monitor.stage("judge_load"):
        runtime = Runtime.load(
            Judge.repository,
            Judge.revision,
            Precision.FP16,
            torch.device("cuda", args.device),
        )
        judge = Judge(runtime, args.batch, args.budget)
    for i, path in enumerate(args.files):
        name = f"review_{i}"
        with monitor.stage(name):
            root = args.out / name
            info = {
                "path": str(path),
                "judge": Judge.repository,
                "revision": Judge.revision,
                "precision": Precision.FP16,
                "batch": args.batch,
                "budget": args.budget,
            }
            (root / "input.json").write_text(
                json.dumps(info, indent=2), encoding="utf-8"
            )
            judge.run(path, root / "ratings.jsonl")


if __name__ == "__main__":
    main()
