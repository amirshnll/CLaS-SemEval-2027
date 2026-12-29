import argparse
import json
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass
from itertools import groupby
from pathlib import Path

import torch

from steering.competition import Corpus, Model, Track
from steering.coverage import Coverage
from steering.decoder import Precision, Runtime
from steering.language import Detector
from steering.monitor import Monitor
from steering.prefix import Prefix, PulseBatch
from steering.store import PlanStore


@dataclass(frozen=True)
class Item:
    source: str
    target: str
    index: int

    @property
    def pair(self) -> tuple[str, str]:
        return self.source, self.target


@dataclass(frozen=True)
class Matrix:
    runtime: Runtime
    detector: Detector
    plans: dict[tuple[str, str], Prefix]

    @staticmethod
    def schedule(coverage: Coverage, indices: Sequence[int]) -> list[Item]:
        if (
            not indices
            or len(set(indices)) != len(indices)
            or min(indices) < 0
        ):
            raise ValueError("Choose distinct question indices")
        return [Item(s, t, i) for s, t in coverage.pairs for i in indices]

    @staticmethod
    def batches(
        items: Sequence[Item], plans: dict[tuple[str, str], Prefix], batch: int
    ) -> Iterator[list[Item]]:
        if batch < 1:
            raise ValueError("Invalid batch size")

        def layer(item: Item) -> int:
            return plans[item.pair].layer

        for _, group in groupby(sorted(items, key=layer), key=layer):
            rows = list(group)
            for start in range(0, len(rows), batch):
                stop = start + batch
                yield rows[start:stop]

    @torch.inference_mode()
    def probe(
        self,
        items: list[Item],
        questions: Corpus,
        out: Path,
        batch: int,
        limit: int,
    ) -> dict[Item, bool]:
        if not 1 <= limit <= 1024:
            raise ValueError("Invalid probe length")
        prompts = {
            code: questions.lines(code)
            for code in dict.fromkeys(x.source for x in items)
        }
        results: dict[Item, bool] = {}
        decoder = self.runtime.decoder
        with out.open("x", encoding="utf-8") as file:
            for group in self.batches(items, self.plans, batch):
                lines = [prompts[i.source][i.index] for i in group]
                choices = [self.plans[i.pair] for i in group]
                pulse = PulseBatch.paired(self.runtime.encode(lines), choices)
                with pulse.apply(decoder.layer(choices[0].layer).block):
                    ids = decoder.generate(pulse.tokens, limit)
                for item, answer in zip(
                    group, self.runtime.decode(ids), strict=True
                ):
                    label = self.detector.identify(answer)
                    results[item] = item.target == label
                    row = asdict(item) | {"answer": answer, "detected": label}
                    file.write(json.dumps(row, ensure_ascii=False) + "\n")
                file.flush()
                print(len(results), len(items), flush=True)
        return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model", required=True, type=Model, choices=[Model.LLAMA, Model.AYA]
    )
    parser.add_argument(
        "--t3-target", default="ja", choices=["ja", "de", "ru"]
    )
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--plans", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--questions-dir", required=True, type=Path)
    parser.add_argument("--indices", type=int, nargs="+", required=True)
    parser.add_argument("--batch", type=int, default=40)
    parser.add_argument("--limit", type=int, default=64)
    args = parser.parse_args()
    model: Model = args.model
    monitor = Monitor(args.out)
    coverage = Coverage(args.t3_target)
    items = Matrix.schedule(coverage, args.indices)
    store = PlanStore(args.plans)
    device = torch.device("cuda", args.device)
    plans: dict[tuple[str, str], Prefix] = {}
    with monitor.stage("load"):
        for s, t in coverage.pairs:
            plan = store.resolve(model.identity(s, t, Precision.FP16), device)
            if not isinstance(plan, Prefix):
                raise TypeError("This diagnostic requires compact plans")
            plans[s, t] = plan
        runtime = Runtime.load(
            model.value, model.revision, Precision.FP16, device
        )
        matrix = Matrix(runtime, Detector.load(), plans)
    with monitor.stage("probe"):
        results = matrix.probe(
            items,
            Corpus(args.questions_dir),
            args.out / "answers.jsonl",
            args.batch,
            args.limit,
        )
        tracks = {}
        for track in ("t1", "t2", "t3"):
            pairs = set(Track(track, args.t3_target).pairs())
            rows = [hit for key, hit in results.items() if key.pair in pairs]
            tracks[track] = {
                "hits": sum(rows),
                "size": len(rows),
                "rate": sum(rows) / len(rows),
            }
        info = vars(args) | {
            "precision": Precision.FP16,
            "revision": model.revision,
            "tracks": tracks,
        }
        (args.out / "probe.json").write_text(
            json.dumps(info, default=str, indent=2), encoding="utf-8"
        )
        print(tracks, flush=True)


if __name__ == "__main__":
    main()
