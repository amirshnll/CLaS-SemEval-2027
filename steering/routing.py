import argparse
import json
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass
from itertools import groupby
from pathlib import Path

import torch
from torch import Tensor

from steering.adaptive import Correction, Option
from steering.calibration import Plan
from steering.competition import Corpus, Model
from steering.coverage import Coverage
from steering.decoder import Precision, Runtime
from steering.guard import Review
from steering.language import Detector
from steering.meaning import Anchors, Encoder
from steering.moments import Profiles
from steering.monitor import Monitor
from steering.onset import Search
from steering.prefix import PulseBatch
from steering.ranking import Assessment
from steering.selection import Development
from steering.store import PlanStore

Pair = tuple[str, str]


class Selection:
    @staticmethod
    def choose(rows: Sequence[Review]) -> Review:
        if (
            not rows
            or not rows[0].rows
            or len({len(r.rows) for r in rows}) != 1
            or len({r.name for r in rows}) != len(rows)
        ):
            raise ValueError(
                "Compare distinct interventions on matched prompts"
            )
        old = rows[0]
        safe = [
            r
            for r in rows
            if r.rate >= old.rate
            and r.matched >= old.matched
            and r.repetition <= old.repetition + 0.03
            and r.score >= old.score
        ]
        best = max(safe, key=Search.utility)
        return (
            best if Search.utility(best) > Search.utility(old) + 0.03 else old
        )

    @staticmethod
    def shortlist(rows: dict[Option, Review]) -> list[Option]:
        base = [opt for opt in rows if opt.method == "base"]
        if len(base) != 1:
            raise ValueError("Missing or repeated baseline")
        others = sorted(
            (opt for opt in rows if opt.method != "base"),
            key=lambda opt: Search.utility(rows[opt]),
            reverse=True,
        )
        return base + others[:2]

    @staticmethod
    def grid(model: Model, layer: int) -> list[Option]:
        options = [Option("base", layer, 1.0), Option("scaled", layer, 1.0)]
        if model == Model.LLAMA:
            settings = [
                (12, 2.0, 0.5),
                (12, 3.5, 0.5),
                (16, 2.0, 0.5),
                (10, 2.0, 1.0),
            ]
            stream = [(20, 2.5), (20, 5.0), (16, 3.5)]
        elif model == Model.AYA:
            settings = [
                (10, 1.5, 1.0),
                (16, 2.0, 0.5),
                (16, 2.5, 1.0),
                (21, 2.5, 0.5),
            ]
            stream = [(4, 5.0), (4, 10.0), (13, 5.0)]
        else:
            settings = [(4, 2.0, 0.5)]
            stream = [(4, 1.0)]
        return (
            options
            + [Option("boundary", *s) for s in settings]
            + [Option("stream", i, scale) for i, scale in stream]
        )


@dataclass(frozen=True)
class Challenger:
    source: str
    target: str
    option: Option
    factors: Tensor

    @property
    def pair(self) -> Pair:
        return self.source, self.target

    @property
    def group(self) -> tuple[int, bool]:
        return self.option.layer, self.option.method == "stream"

    @staticmethod
    def batches(
        items: Sequence["Challenger"], budget: int
    ) -> Iterator[list["Challenger"]]:
        if (
            not items
            or len({len(i.factors) for i in items}) != 1
            or not 0 < len(items[0].factors) <= budget
        ):
            raise ValueError("Batch must fit a complete comparison")
        size = budget // len(items[0].factors)
        for _, group in groupby(
            sorted(items, key=lambda i: i.group), key=lambda i: i.group
        ):
            members = list(group)
            for i in range(0, len(members), size):
                stop = i + size
                yield members[i:stop]


@dataclass(frozen=True)
class Router:
    model: Model
    runtime: Runtime
    encoder: Encoder
    detector: Detector
    plans: dict[Pair, Correction]
    budget: int

    def references(
        self, questions: dict[str, list[str]], limit: int
    ) -> dict[str, Anchors]:
        codes = list(questions)
        width = len(questions[codes[0]])
        step = self.budget // width
        if not step or any(len(q) != width for q in questions.values()):
            raise ValueError(
                "Expected equally sized sets of development questions"
            )
        anchors = {}
        for i in range(0, len(codes), step):
            stop = i + step
            group = codes[i:stop]
            tokens = self.runtime.encode(
                [q for code in group for q in questions[code]]
            )
            answers = self.runtime.decode(
                self.runtime.decoder.generate(tokens, limit)
            )
            for j, code in enumerate(group):
                first = j * width
                last = first + width
                anchors[code] = self.encoder.anchor(answers[first:last])
        return anchors

    def generate(
        self,
        jobs: list[Challenger],
        questions: dict[str, list[str]],
        limit: int,
    ) -> list[str]:
        tokens = self.runtime.encode(
            [q for job in jobs for q in questions[job.source]]
        )
        layer, stream = jobs[0].group
        decoder = self.runtime.decoder
        block = decoder.layer(layer).block
        if stream:
            updates = [
                j.factors[:, None]
                * self.plans[j.pair].difference(layer)
                * j.option.strength
                for j in jobs
            ]
            with Correction.stream(block, torch.cat(updates)):
                result = decoder.generate(tokens, limit)
        else:
            prefixes = [
                self.plans[j.pair].prefix(j.option)
                for j in jobs
                for _ in range(len(j.factors))
            ]
            pulses = Correction.modulate(
                PulseBatch.paired(tokens, prefixes),
                torch.cat([j.factors for j in jobs]),
            )
            with pulses.apply(block):
                result = decoder.generate(tokens, limit)
        return self.runtime.decode(result)

    def evaluate(
        self,
        grid: dict[Pair, list[Option]],
        questions: dict[str, list[str]],
        limit: int,
    ) -> dict[Pair, dict[Option, Review]]:
        anchors = self.references(questions, limit)
        rows: dict[Pair, dict[Option, Review]] = {pair: {} for pair in grid}
        regular: list[Challenger] = []
        special: list[Challenger] = []
        for pair, options in grid.items():
            source, target = pair
            tokens = self.runtime.encode(questions[source])
            correction = self.plans[pair]
            factors = correction.gains(tokens, {o.layer for o in options})
            for option in options:
                f = factors[option.layer]
                job = Challenger(
                    source,
                    target,
                    option,
                    torch.ones_like(f) if option.method == "base" else f,
                )
                if isinstance(
                    correction.incumbent, Plan
                ) and option.method in {
                    "base",
                    "scaled",
                }:
                    special.append(job)
                else:
                    regular.append(job)
        groups = (
            list(Challenger.batches(regular, self.budget)) if regular else []
        )
        groups.extend([item] for item in special)
        for number, group in enumerate(groups, 1):
            job = group[0]
            if len(group) == 1 and isinstance(
                self.plans[job.pair].incumbent, Plan
            ):
                batch = self.runtime.encode(questions[job.source])
                with self.plans[job.pair].apply(
                    batch, job.option, job.factors
                ):
                    answers = self.runtime.decode(
                        self.runtime.decoder.generate(batch, limit)
                    )
            else:
                answers = self.generate(group, questions, limit)
            vectors = self.encoder.encode(answers)
            for i, item in enumerate(group):
                size = len(item.factors)
                part = slice(i * size, (i + 1) * size)
                metrics = anchors[item.source].compare(
                    answers[part], vectors[part]
                )
                assessments = tuple(
                    Assessment(self.detector.identify(a) == item.target, q)
                    for a, q in zip(answers[part], metrics, strict=True)
                )
                rows[item.pair][item.option] = Review(
                    item.option.name, assessments
                )
            if number % 10 == 0:
                print(number, len(groups), flush=True)
        return rows

    @torch.inference_mode()
    def tune(
        self,
        development: dict[str, Development],
        root: Path,
        screen: int = 40,
        confirm: int = 96,
    ) -> None:
        grid = {
            pair: Selection.grid(self.model, c.initial.layer)
            for pair, c in self.plans.items()
        }
        with Monitor(root).stage("screen"):
            initial = self.evaluate(
                grid, {s: d.screen for s, d in development.items()}, screen
            )
        finalists = {
            p: Selection.shortlist(scores) for p, scores in initial.items()
        }
        with Monitor(root).stage("confirm"):
            checked = self.evaluate(
                finalists,
                {s: d.confirm for s, d in development.items()},
                confirm,
            )
        routes: dict[str, dict[str, object]] = {}
        changes = 0
        for pair, options in finalists.items():
            reviews = [checked[pair][o] for o in options]
            winner = Selection.choose(reviews)
            chosen = next(o for o in options if o.name == winner.name)
            changes += int(chosen.method != "base")
            routes["_to_".join(pair)] = {
                "option": asdict(chosen),
                "screen": [initial[pair][o].report() for o in grid[pair]],
                "confirm": [r.report() for r in reviews],
            }
        info = {
            "model": self.model.value,
            "revision": self.model.revision,
            "routes": routes,
        }
        (root / "routes.json").write_text(
            json.dumps(info, indent=2, allow_nan=False), encoding="utf-8"
        )
        print("selected", changes, "of", len(routes), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, type=Model)
    parser.add_argument("--precision", type=Precision, default=Precision.BF16)
    parser.add_argument("--profiles", required=True, type=Path)
    parser.add_argument("--plans", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--screen", required=True, type=Path)
    parser.add_argument("--confirm", required=True, type=Path)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--batch", type=int, default=48)
    parser.add_argument(
        "--t3-target", default="ja", choices=["ja", "de", "ru"]
    )
    args = parser.parse_args()
    model: Model = args.model
    device = torch.device("cuda", args.device)
    with Monitor(args.out).stage("setup"):
        profiles = Profiles.load(args.profiles, model, args.precision, device)
        runtime = Runtime.load(
            model.value, model.revision, args.precision, device
        )
        store = PlanStore(args.plans)
        pairs = (
            Coverage(args.t3_target).pairs
            if model != Model.SMOKE
            else [("en", "ja"), ("en", "fa")]
        )
        plans = {
            (s, t): Correction(
                runtime,
                profiles,
                s,
                t,
                store.resolve(model.identity(s, t, args.precision), device),
            )
            for s, t in pairs
        }
        dev = {
            s: Development(
                Corpus(args.screen).lines(s), Corpus(args.confirm).lines(s)
            )
            for s in dict.fromkeys(s for s, t in pairs)
        }
        router = Router(
            model,
            runtime,
            Encoder.load(device),
            Detector.load(),
            plans,
            args.batch,
        )
        (args.out / "run.json").write_text(
            json.dumps(
                vars(args) | {"revision": model.revision},
                default=str,
                indent=2,
            ),
            encoding="utf-8",
        )
    router.tune(dev, args.out)


if __name__ == "__main__":
    main()
