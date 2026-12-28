import argparse
import json
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path

import torch

from steering.adaptive import Correction, Option
from steering.campaign import RouteBook
from steering.competition import Corpus, Model
from steering.decoder import Precision, Runtime
from steering.exit_control import ExitController, ExitPolicy
from steering.exit_review import ExitReview, Panel
from steering.forecast import Forecast
from steering.guard import Review
from steering.language import Detector
from steering.meaning import Encoder
from steering.moments import Profiles
from steering.monitor import Monitor
from steering.recovery import Recovery
from steering.reselection import Reselection
from steering.retuning import Retuning, Split
from steering.selection import Evaluator
from steering.store import PlanStore
from steering.study import Study


@dataclass(frozen=True)
class ExitStudy:
    model: Model
    precision: Precision
    tuning: Retuning

    def run(
        self,
        route: dict[str, object],
        state: dict[str, object],
        prompts: list[str],
        root: Path,
    ) -> dict[str, object]:
        runner = self.tuning.correction
        runtime = runner.runtime
        key = self.model.identity(runner.source, runner.target, self.precision)
        config = route.get("recovery")
        settings = route.get("option")
        if (
            not isinstance(config, dict)
            or not isinstance(settings, dict)
            or "exit" in route
            or "feedback" in route
        ):
            raise ValueError("Choose one recovery route without feedback or forecasts")
        option = Option(**settings)
        recovery = Recovery(**config)
        keys = tuple(sha256(Split.normalized(q).encode()).hexdigest() for q in prompts)
        if (
            option.method not in {"stream", "fixed"}
            or len(keys) < Reselection().minimum
            or len(set(keys)) != len(keys)
            or not all(q.strip() for q in prompts)
        ):
            raise ValueError("Use continuous steering and fresh independent questions")
        policies = {
            "restore": ExitPolicy(),
            "adaptive": ExitPolicy(0.4),
            "early": ExitPolicy(early=True),
        }
        forecast = Forecast.read(
            {"forecast": state, "policy": asdict(policies["restore"])}, key
        )
        probe = forecast.build(runtime.device, len(runtime.tokenizer), prompts)
        evaluator = Evaluator(self.tuning.encoder, self.tuning.detector, key.target)
        panels = []
        with Monitor(root).stage("reference"):
            raw = self.tuning.answers(prompts, 1024, None)
            anchors = self.tuning.encoder.anchor(raw)
            Study.save(root / "reference" / "answers.json", raw)
            Study.save(root / "questions.json", keys)
        for label in ["previous", *policies]:
            answers: list[str] = []
            events: list[list[int]] = []
            trace: list[list[dict[str, float]]] = []
            with Monitor(root).stage(label):
                for start in range(0, len(prompts), self.tuning.batch):
                    tokens = runtime.encode(prompts[start : start + self.tuning.batch])
                    watch = (
                        ExitController(probe, policies[label])
                        if label in policies
                        else None
                    )
                    result = recovery.generate(runner, tokens, option, 1024, watch)
                    answers.extend(runtime.decode(result.tokens))
                    events.extend(result.events)
                    if watch is not None:
                        trace.extend(watch.readings())
                if (
                    len(answers) != len(keys)
                    or len(events) != len(keys)
                    or label in policies
                    and len(trace) != len(keys)
                ):
                    raise ValueError("Incomplete exit trial")
                review = Review(label, tuple(evaluator.assess(anchors, answers)))
                panels.append(Panel(keys, review))
                Study.save(root / label / "answers.json", answers)
                Study.save(root / label / "scores.json", review.report())
                Study.save(root / label / "events.json", events)
                if trace:
                    Study.save(root / label / "trace.json", trace)
        decision = ExitReview().decide(panels[:1], panels[1:])
        Study.save(root / "decision.json", asdict(decision))
        if decision.selected == "previous":
            return route
        return route | {
            "exit": {"forecast": state, "policy": asdict(policies[decision.selected])}
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    for arg in ("routes", "forecast", "profiles", "plans", "questions-dir", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--batch", type=int, default=14)
    args = parser.parse_args()
    state = json.loads(args.forecast.read_text(encoding="utf-8"))
    model = Model(state["model"])
    precision = Precision(state["precision"])
    s, t = state["source"], state["target"]
    key = model.identity(s, t, precision)
    book = RouteBook.read(args.routes, model, precision, [(s, t)], "v7")
    if (s, t) not in book.recovery or (s, t) in book.forecasts:
        raise ValueError("Supply the original V7 recovery route")
    routes = json.loads(args.routes.read_text(encoding="utf-8"))["routes"]
    questions = Corpus(args.questions_dir).lines(s)
    root: Path = args.out
    root.mkdir(exist_ok=False, parents=True)
    device = torch.device("cuda", args.device)
    with Monitor(root).stage("setup"):
        profiles = Profiles.load(args.profiles, model, precision, device)
        runtime = Runtime.load(model.value, model.revision, precision, device)
        plan = PlanStore(args.plans).resolve(key, device)
        tuning = Retuning(
            Correction(runtime, profiles, s, t, plan),
            Encoder.load(device),
            Detector.load(),
            args.batch,
        )
        Study.save(
            root / "run.json",
            json.loads(json.dumps(vars(args) | asdict(key), default=str)),
        )
    study = ExitStudy(model, precision, tuning)
    routes[key.pair] = study.run(routes[key.pair], state, questions, root)
    Retuning.save(root, model, precision, routes)


if __name__ == "__main__":
    main()
