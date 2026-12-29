import argparse
import hashlib
import json
from dataclasses import asdict, dataclass
from math import isfinite
from pathlib import Path
from statistics import fmean

import torch

from steering.adaptive import Correction, Option
from steering.baselines import DiffMean
from steering.campaign import RouteBook
from steering.competition import Corpus, Model
from steering.coverage import Coverage
from steering.decoder import Precision, Runtime
from steering.guard import Review
from steering.language import Detector
from steering.meaning import Encoder, Fidelity
from steering.moments import Profiles
from steering.monitor import Monitor
from steering.ranking import Assessment
from steering.reselection import Reselection
from steering.routing import Selection
from steering.selection import Development, Evaluator
from steering.store import PlanStore


@dataclass(frozen=True)
class Candidates:
    model: Model

    def options(
        self, current: Option, scores: dict[Option, float]
    ) -> list[Option]:
        if (
            current not in scores
            or len(scores) < 2
            or not all(map(isfinite, scores.values()))
        ):
            raise ValueError("Missing or invalid historical comparison")
        fixed = DiffMean.for_model(self.model)
        reference = Option("fixed", fixed.layer, fixed.strength)
        alternative = max(
            (o for o in scores if o != current), key=scores.__getitem__
        )
        return list(dict.fromkeys([current, reference, alternative]))

    def recover(
        self,
        current: Option,
        layer: int,
        history: dict[str, list[dict[str, object]]],
    ) -> list[Option]:
        grid = {o.name: o for o in Selection.grid(self.model, layer)}
        scores: dict[Option, float] = {}
        for entry in history["confirm"]:
            rows = entry["rows"]
            if not isinstance(rows, list) or not rows:
                raise ValueError("Missing confirmation evidence")
            option = grid[str(entry["name"])]
            scores[option] = fmean(
                Reselection.utility(
                    Assessment(r["hit"], Fidelity(**r["fidelity"]))
                )
                for r in rows
            )
        return self.options(current, scores)


@dataclass(frozen=True)
class Split:
    data: Development

    @staticmethod
    def normalized(q: str) -> str:
        return " ".join(q.casefold().split())

    def validate(self, excluded: list[str]) -> None:
        seen = {self.normalized(q) for q in excluded}
        for group in (self.data.screen, self.data.confirm):
            if len(group) < Reselection().minimum:
                raise ValueError("Use at least 28 fresh questions per round")
            for question in group:
                key = self.normalized(question)
                if key in seen:
                    raise ValueError("Overlapping development questions")
                seen.add(key)


@dataclass(frozen=True)
class Retuning:
    correction: Correction
    encoder: Encoder
    detector: Detector
    batch: int

    def __post_init__(self) -> None:
        if self.batch < 1:
            raise ValueError("Invalid batch size")

    def answers(
        self, questions: list[str], limit: int, option: Option | None
    ) -> list[str]:
        runtime = self.correction.runtime
        answers: list[str] = []
        for start in range(0, len(questions), self.batch):
            stop = start + self.batch
            tokens = runtime.encode(questions[start:stop])
            if option is None:
                ids = runtime.decoder.generate(tokens, limit)
            else:
                ids, _ = self.correction.generate(tokens, option, limit)
            answers.extend(runtime.decode(ids))
        return answers

    @torch.inference_mode()
    def evaluate(
        self, questions: list[str], options: list[Option], limit: int
    ) -> list[Review]:
        reference = self.encoder.anchor(self.answers(questions, limit, None))
        evaluator = Evaluator(
            self.encoder, self.detector, self.correction.target
        )
        reviews = []
        for option in options:
            answers = self.answers(questions, limit, option)
            rows = evaluator.assess(reference, answers)
            reviews.append(Review(option.name, tuple(rows)))
        return reviews

    def select(
        self, data: Development, options: list[Option], root: Path
    ) -> dict[str, object]:
        Split(data).validate([])
        monitor = Monitor(root)
        with monitor.stage("screen"):
            screen = self.evaluate(data.screen, options, 256)
        index = {o.name: o for o in options}
        finalists = [index[name] for name in Reselection.finalists(screen)]
        with monitor.stage("confirm"):
            confirmed = self.evaluate(data.confirm, finalists, 1024)
        decision = Reselection().decide(confirmed)
        return {
            "option": asdict(index[decision.winner]),
            "decision": asdict(decision),
            "screen": [r.report() for r in screen],
            "confirm": [r.report() for r in confirmed],
            "questions": {
                k: [hashlib.sha256(q.encode()).hexdigest() for q in group]
                for k, group in (
                    ("screen", data.screen),
                    ("confirm", data.confirm),
                )
            },
        }

    @staticmethod
    def save(
        root: Path,
        model: Model,
        precision: Precision,
        routes: dict[str, dict[str, object]],
    ) -> None:
        info = {
            "model": model.value,
            "revision": model.revision,
            "method": "predictive",
            "routes": routes,
            "policy": asdict(Reselection()),
        }
        settings = root / "run.json"
        if not settings.exists():
            settings.write_text(
                json.dumps({"precision": precision.value}), encoding="utf-8"
            )
        tmp = root / "routes.tmp"
        tmp.write_text(
            json.dumps(info, indent=2, allow_nan=False), encoding="utf-8"
        )
        tmp.replace(root / "routes.json")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Model, required=True)
    parser.add_argument("--precision", type=Precision, default=Precision.BF16)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--batch", type=int, default=14)
    parser.add_argument("--pairs", nargs="+", required=True)
    parser.add_argument("--t3-target", default="ja")
    for arg in ("profiles", "plans", "routes", "screen", "confirm", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--exclude", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    model: Model = args.model
    precision: Precision = args.precision
    pairs = {s + "_to_" + t: (s, t) for s, t in Coverage(args.t3_target).pairs}
    if not set(args.pairs) <= pairs.keys() or len(set(args.pairs)) != len(
        args.pairs
    ):
        raise ValueError("Select distinct track pairs")
    requested = [pairs[k] for k in args.pairs]
    old = RouteBook.read(args.routes, model, precision, requested)
    history = json.loads(args.routes.read_text(encoding="utf-8"))["routes"]
    questions: dict[str, Development] = {}
    for source, _ in requested:
        data = Development(
            Corpus(args.screen).lines(source),
            Corpus(args.confirm).lines(source),
        )
        Split(data).validate(
            [q for path in args.exclude for q in Corpus(path).lines(source)]
        )
        questions[source] = data
    root: Path = args.out
    root.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda", args.device)
    with Monitor(root).stage("setup"):
        profiles = Profiles.load(args.profiles, model, precision, device)
        runtime = Runtime.load(model.value, model.revision, precision, device)
        encoder = Encoder.load(device)
        detector = Detector.load()
        store = PlanStore(args.plans)
        (root / "run.json").write_text(
            json.dumps(
                vars(args) | {"revision": model.revision},
                default=str,
                indent=2,
            ),
            encoding="utf-8",
        )
    routes: dict[str, dict[str, object]] = {}
    for s, t in requested:
        identity = model.identity(s, t, precision)
        correction = Correction(
            runtime, profiles, s, t, store.resolve(identity, device)
        )
        options = Candidates(model).recover(
            old.get(s, t), correction.initial.layer, history[identity.pair]
        )
        runner = Retuning(correction, encoder, detector, args.batch)
        route = runner.select(questions[s], options, root / identity.pair)
        routes[identity.pair] = route
        Retuning.save(root, model, precision, routes)
        print(identity.pair, route["decision"], flush=True)


if __name__ == "__main__":
    main()
