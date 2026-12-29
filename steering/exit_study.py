import argparse
import json
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from pathlib import Path

import torch

from steering.adaptive import Correction, Option
from steering.campaign import RouteBook
from steering.competition import Corpus, Model
from steering.cues import TokenCues
from steering.decoder import Precision, Runtime
from steering.exit_control import ExitController, ExitPolicy
from steering.exit_review import ExitReview, Panel
from steering.forecast import Forecast
from steering.guard import Review
from steering.language import Detector
from steering.language_fit import WindowLabels
from steering.meaning import Encoder
from steering.moments import Profiles
from steering.monitor import Monitor
from steering.onsets import Onsets
from steering.recovery import Recovery
from steering.reselection import Reselection
from steering.retuning import Retuning, Split
from steering.selection import Evaluator
from steering.store import PlanStore
from steering.study import Study


@dataclass(frozen=True)
class ExitArm:
    recovery: Recovery
    policy: ExitPolicy | None = None

    def export(
        self, route: dict[str, object], state: dict[str, object]
    ) -> dict[str, object]:
        record = route | {"recovery": asdict(self.recovery)}
        if self.policy is not None and self.policy.preview != 0:
            record["exit"] = {"forecast": state, "policy": asdict(self.policy)}
        return record


@dataclass(frozen=True)
class ExitStudy:
    model: Model
    precision: Precision
    tuning: Retuning
    anticipate: bool = False
    horizon: int = 1

    def __post_init__(self) -> None:
        if self.horizon != 1 and (
            not self.anticipate or self.model != Model.LLAMA
        ):
            raise ValueError(
                "Multi-token comparisons require anticipation on Llama"
            )

    @staticmethod
    def arms(
        recovery: Recovery, anticipate: bool, horizon: int = 1
    ) -> dict[str, ExitArm]:
        if horizon != 1:
            if not anticipate or recovery.escape:
                raise ValueError(
                    "Compare multi-token forecasts against unmodified recovery"
                )
            forecast = ExitPolicy(
                high=0.4, preview=8.0, filtered=True, horizon=horizon
            )
            return {
                "previous": ExitArm(recovery, replace(forecast, preview=0.0)),
                "anticipate": ExitArm(recovery, forecast),
                "context": ExitArm(replace(recovery, escape=0.7, patience=24)),
                "mild": ExitArm(replace(recovery, escape=0.35, patience=24)),
                "density": ExitArm(
                    replace(recovery, escape=0.7, min_matches=16)
                ),
            }
        if not anticipate:
            return {
                "previous": ExitArm(recovery),
                "restore": ExitArm(recovery, ExitPolicy()),
                "adaptive": ExitArm(recovery, ExitPolicy(0.4)),
                "early": ExitArm(recovery, ExitPolicy(early=True)),
            }
        if recovery.escape:
            raise ValueError("Compare escape against unmodified recovery")
        forecast = ExitPolicy(high=0.65, preview=3.5, filtered=True)
        damped = replace(recovery, escape=0.35)
        return {
            "previous": ExitArm(recovery, replace(forecast, preview=0.0)),
            "anticipate": ExitArm(recovery, forecast),
            "damped": ExitArm(damped),
            "strong": ExitArm(replace(recovery, escape=0.7)),
            "combined": ExitArm(damped, forecast),
        }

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
            raise ValueError(
                "Choose one recovery route without feedback or forecasts"
            )
        option = Option(**settings)
        recovery = Recovery(**config)
        keys = tuple(
            sha256(Split.normalized(q).encode()).hexdigest() for q in prompts
        )
        if (
            (
                option.method not in {"stream", "fixed"}
                and not (self.horizon > 1 and option.method == "base")
            )
            or len(keys) < Reselection().minimum
            or len(set(keys)) != len(keys)
            or not all(q.strip() for q in prompts)
        ):
            raise ValueError(
                "Use compatible steering and fresh independent questions"
            )
        arms = self.arms(recovery, self.anticipate, self.horizon)
        forecast = Forecast.read(
            {"forecast": state, "policy": asdict(ExitPolicy())}, key
        )
        probe = forecast.build(runtime.device, len(runtime.tokenizer), prompts)
        evaluator = Evaluator(
            self.tuning.encoder, self.tuning.detector, key.target
        )
        panels = []
        with Monitor(root).stage("reference"):
            cues = (
                TokenCues.load(
                    runtime.tokenizer,
                    probe.table[:, 0],
                    key.source,
                    key.target,
                )
                if self.anticipate
                else None
            )
            raw = self.tuning.answers(prompts, 1024, None)
            anchors = self.tuning.encoder.anchor(raw)
            Study.save(root / "reference" / "answers.json", raw)
            Study.save(root / "questions.json", keys)
        audit = (
            Onsets(
                WindowLabels(
                    runtime.tokenizer, self.tuning.detector, key.target
                ),
                key.source,
                cues,
            )
            if cues is not None
            else None
        )
        stops: list[int] = []
        if audit is not None:
            generation = runtime.decoder.model.generation_config
            eos = generation.eos_token_id if generation is not None else None
            if eos is not None:
                stops = eos if isinstance(eos, list) else [eos]
        for label, arm in arms.items():
            answers: list[str] = []
            events: list[list[int]] = []
            trace: list[list[dict[str, float]]] = []
            generated: list[list[int]] = []
            with Monitor(root).stage(label):
                for start in range(0, len(prompts), self.tuning.batch):
                    stop = start + self.tuning.batch
                    tokens = runtime.encode(prompts[start:stop])
                    watch = (
                        ExitController(probe, arm.policy, cues)
                        if arm.policy is not None
                        else None
                    )
                    result = arm.recovery.generate(
                        runner, tokens, option, 1024, watch
                    )
                    answers.extend(runtime.decode(result.tokens))
                    events.extend(result.events)
                    if audit is not None:
                        generated.extend(result.tokens.tolist())
                    if watch is not None:
                        trace.extend(watch.readings())
                if (
                    len(answers) != len(keys)
                    or len(events) != len(keys)
                    or arm.policy is not None
                    and len(trace) != len(keys)
                ):
                    raise ValueError("Incomplete exit trial")
                review = Review(
                    label, tuple(evaluator.assess(anchors, answers))
                )
                panels.append(Panel(keys, review))
                Study.save(root / label / "answers.json", answers)
                Study.save(root / label / "scores.json", review.report())
                Study.save(root / label / "events.json", events)
                Study.save(root / label / "settings.json", asdict(arm))
                if trace:
                    Study.save(root / label / "trace.json", trace)
                if audit is not None:
                    reports = []
                    for ids, row in zip(
                        generated,
                        trace or [[] for _ in generated],
                        strict=True,
                    ):
                        if self.horizon > 1 and label == "previous":
                            report = audit.exact(ids, row, stops)
                        else:
                            warnings = (
                                [int(item["step"]) for item in row]
                                if self.horizon == 1
                                else []
                            )
                            report = audit.measure(ids, warnings, stops)
                        reports.append(asdict(report))
                    Study.save(root / label / "tokens.json", generated)
                    Study.save(root / label / "onsets.json", reports)
        decision = ExitReview().decide(panels[:1], panels[1:])
        Study.save(root / "decision.json", asdict(decision))
        if decision.selected == "previous":
            return route
        return arms[decision.selected].export(route, state)


def main() -> None:
    parser = argparse.ArgumentParser()
    for arg in (
        "routes",
        "forecast",
        "profiles",
        "plans",
        "questions-dir",
        "out",
    ):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--batch", type=int, default=14)
    parser.add_argument("--anticipate", action="store_true")
    parser.add_argument(
        "--horizon", type=int, choices=[1, *range(6, 17)], default=1
    )
    args = parser.parse_args()
    state = json.loads(args.forecast.read_text(encoding="utf-8"))
    model = Model(state["model"])
    precision = Precision(state["precision"])
    s, t = state["source"], state["target"]
    key = model.identity(s, t, precision)
    book = RouteBook.read(
        args.routes, model, precision, [(s, t)], "predictive"
    )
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
    study = ExitStudy(
        model,
        precision,
        tuning,
        args.anticipate or args.horizon > 1,
        args.horizon,
    )
    routes[key.pair] = study.run(routes[key.pair], state, questions, root)
    Retuning.save(root, model, precision, routes)


if __name__ == "__main__":
    main()
