import argparse
import json
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path

import torch
from torch import Tensor

from steering.competition import Corpus, Model
from steering.coverage import Coverage
from steering.decoder import Precision, Runtime
from steering.guard import Review
from steering.language import Detector
from steering.meaning import Anchors, Encoder
from steering.monitor import Monitor
from steering.onset import Search
from steering.prefix import Prefix, PulseBatch
from steering.ranking import Assessment
from steering.store import PlanStore
from steering.transition import Transition


@dataclass(frozen=True)
class Alternative:
    source: str
    target: str
    method: str
    prefix: Prefix


@dataclass(frozen=True)
class Source:
    questions: dict[str, list[str]]
    references: dict[str, Anchors]
    states: dict[str, dict[int, Tensor]]
    limit: int

    @staticmethod
    def width(questions: dict[str, list[str]]) -> int:
        sizes = {len(items) for items in questions.values()}
        if (
            len(sizes) != 1
            or min(sizes) < 2
            or any(
                len(set(items)) != len(items) for items in questions.values()
            )
        ):
            raise ValueError(
                "Provide the same number of unique prompts for each language"
            )
        return min(sizes)

    @classmethod
    def prepare(
        cls,
        runtime: Runtime,
        encoder: Encoder,
        questions: Corpus,
        training: Corpus,
        codes: Sequence[str],
        layers: list[int],
        limit: int,
    ) -> "Source":
        prompts = {code: questions.lines(code) for code in codes}
        size = cls.width(prompts)
        if size > 40:
            raise ValueError("Use up to 40 prompts per language")
        anchors: dict[str, Anchors] = {}
        states: dict[str, dict[int, Tensor]] = {}
        block = 40 // size
        for start in range(0, len(codes), block):
            stop = start + block
            group = codes[start:stop]
            tokens = runtime.encode(
                [text for code in group for text in prompts[code]]
            )
            answers = runtime.decode(runtime.decoder.generate(tokens, limit))
            for i, code in enumerate(group):
                first = i * size
                last = first + size
                anchors[code] = encoder.anchor(answers[first:last])
        terminal = None
        for code in codes:
            texts = training.lines(code)[:32]
            if len(texts) != 32:
                raise ValueError(f"Missing training sentences for {code}")
            tokens = runtime.encode(texts)
            width = Transition.width(tokens)
            suffix = tokens.ids[0, -width:]
            if terminal is not None and not torch.equal(terminal, suffix):
                raise ValueError("Incompatible templates across languages")
            terminal = suffix
            states[code] = Transition.collect(
                runtime.decoder, tokens, layers, width
            )
        return cls(prompts, anchors, states, limit)

    def options(self, s: str, t: str, base: Prefix) -> list[Alternative]:
        candidates = [Alternative(s, t, "base", base)]
        for idx, start in self.states[s].items():
            move = Transition(idx, self.states[t][idx] - start)
            for scale in (1.5, 2.5):
                candidate = move.prefix(scale, 1.0)
                candidates.append(
                    Alternative(s, t, f"layer_{idx}_scale_{scale}", candidate)
                )
        return candidates


@dataclass(frozen=True)
class Transfer:
    runtime: Runtime
    source: Source
    encoder: Encoder
    detector: Detector

    @staticmethod
    def choose(rows: Sequence[Review]) -> Review:
        if not rows or len({len(r.rows) for r in rows}) != 1:
            raise ValueError("Missing or inconsistent development responses")
        old = rows[0]
        safe = [
            r
            for r in rows
            if r.rate >= old.rate
            and r.matched >= old.matched
            and r.repetition <= old.repetition + 0.03
        ]
        new = max(safe, key=Search.utility)
        return new if Search.utility(new) > Search.utility(old) + 0.06 else old

    @staticmethod
    def groups(
        jobs: Sequence[Alternative], questions: int, budget: int
    ) -> Iterator[list[Alternative]]:
        if not 0 < questions <= budget:
            raise ValueError("Batch too small")
        count = budget // questions

        def layer(job: Alternative) -> int:
            return job.prefix.layer

        for _, items in groupby(sorted(jobs, key=layer), key=layer):
            rows = list(items)
            for i in range(0, len(rows), count):
                stop = i + count
                yield rows[i:stop]

    def evaluate(self, group: list[Alternative]) -> list[Review]:
        lines = [
            text for c in group for text in self.source.questions[c.source]
        ]
        count = len(lines) // len(group)
        pulses = PulseBatch.paired(
            self.runtime.encode(lines),
            [c.prefix for c in group for _ in range(count)],
        )
        decoder = self.runtime.decoder
        with pulses.apply(decoder.layer(group[0].prefix.layer).block):
            ids = decoder.generate(pulses.tokens, self.source.limit)
        answers = self.runtime.decode(ids)
        vectors = self.encoder.encode(answers)
        results = []
        for i, c in enumerate(group):
            span = slice(i * count, (i + 1) * count)
            metrics = self.source.references[c.source].compare(
                answers[span], vectors[span]
            )
            labels = [
                self.detector.identify(a) == c.target for a in answers[span]
            ]
            rows = tuple(
                Assessment(hit, score)
                for hit, score in zip(labels, metrics, strict=True)
            )
            results.append(Review(c.method, rows))
        return results

    @torch.inference_mode()
    def tune(
        self,
        model: Model,
        precision: Precision,
        coverage: Coverage,
        base: PlanStore,
        dest: PlanStore,
        root: Path,
        batch: int,
    ) -> None:
        pairs = coverage.pairs
        jobs = []
        for s, t in pairs:
            key = model.identity(s, t, precision)
            if dest.path(key).exists():
                raise FileExistsError(dest.path(key))
            initial = base.resolve(key, self.runtime.device)
            if not isinstance(initial, Prefix):
                raise TypeError("Expected a compact reference plan")
            jobs.extend(self.source.options(s, t, initial))
        table: dict[tuple[str, str], dict[str, Review]] = {
            pair: {} for pair in pairs
        }
        for n, group in enumerate(
            self.groups(jobs, self.source.width(self.source.questions), batch),
            1,
        ):
            for job, r in zip(group, self.evaluate(group), strict=True):
                table[job.source, job.target][job.method] = r
            if n % 10 == 0:
                print("batch", n, flush=True)
        choices = {(c.source, c.target, c.method): c.prefix for c in jobs}
        report = {}
        changes = 0
        for s, t in pairs:
            key = model.identity(s, t, precision)
            scores = table[s, t]
            ratings = [
                scores["base"],
                *[v for k, v in scores.items() if k != "base"],
            ]
            selected = self.choose(ratings)
            changes += int(selected.name != "base")
            dest.save_prefix(key, choices[s, t, selected.name])
            dest.resolve(key, self.runtime.device)
            report[key.pair] = {
                "selected": selected.name,
                "alternatives": [r.report() for r in ratings],
            }
        (root / "routes.json").write_text(
            json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
        )
        print("Updated", changes, "of", len(report), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model", required=True, type=Model, choices=[Model.LLAMA, Model.AYA]
    )
    parser.add_argument("--precision", type=Precision, default=Precision.BF16)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument(
        "--t3-target", default="ja", choices=["ja", "de", "ru"]
    )
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--plans", type=Path, required=True)
    parser.add_argument("--reports", type=Path, required=True)
    parser.add_argument("--probes", type=Path, required=True)
    parser.add_argument("--train-dir", type=Path, default=Path("data/train"))
    parser.add_argument("--layers", type=int, nargs="+", default=[10, 16])
    parser.add_argument("--batch", type=int, default=56)
    args = parser.parse_args()
    model: Model = args.model
    monitor = Monitor(args.reports)
    device = torch.device("cuda", args.device)
    coverage = Coverage(args.t3_target)
    with monitor.stage("setup"):
        runtime = Runtime.load(
            model.value, model.revision, args.precision, device
        )
        detector = Detector.load()
        encoder = Encoder.load(device)
        (args.reports / "run.json").write_text(
            json.dumps(
                vars(args) | {"revision": model.revision},
                default=str,
                indent=2,
            ),
            encoding="utf-8",
        )
    with monitor.stage("directions"):
        source = Source.prepare(
            runtime,
            encoder,
            Corpus(args.probes),
            Corpus(args.train_dir),
            list(coverage.sources),
            args.layers,
            32,
        )
    with monitor.stage("selection"):
        Transfer(runtime, source, encoder, detector).tune(
            model,
            args.precision,
            coverage,
            PlanStore(args.base),
            PlanStore(args.plans),
            args.reports,
            args.batch,
        )


if __name__ == "__main__":
    main()
