import json
from dataclasses import asdict, dataclass
from pathlib import Path

from steering.adaptive import Option
from steering.baselines import DiffMean
from steering.competition import Model
from steering.guard import Review
from steering.meaning import Anchors
from steering.monitor import Monitor
from steering.recovery import Recovery
from steering.reselection import Reselection
from steering.retuning import Retuning
from steering.selection import Evaluator


@dataclass(frozen=True)
class Arm:
    option: Option
    recovery: Recovery


@dataclass(frozen=True)
class RecoveryTrial:
    model: Model
    incumbent: Option
    extended: bool = False

    def arms(self) -> dict[str, Arm]:
        reference = DiffMean.for_model(self.model)
        fixed = Option("fixed", reference.layer, reference.strength)
        continuous = (
            self.incumbent
            if self.incumbent.method in {"stream", "fixed"}
            else fixed
        )
        sustain = 0.35 if self.model == Model.LLAMA else 0.55
        arms = {
            "reactive": Arm(self.incumbent, Recovery()),
            "taper": Arm(continuous, Recovery(sustain, 0.0, 0)),
            "combined": Arm(continuous, Recovery(sustain, 0.8, 24)),
        }
        if self.incumbent != fixed:
            arms["fixed_reactive"] = Arm(fixed, Recovery())
        if self.extended:
            alternate = 0.55 if sustain == 0.35 else 0.35
            arms.update(
                {
                    "stable": Arm(continuous, Recovery(sustain, stable=True)),
                    "initial": Arm(continuous, Recovery(0.0, stable=True)),
                    "moderate": Arm(
                        continuous, Recovery(alternate, stable=True)
                    ),
                }
            )
        return arms

    def fallback(
        self, route: dict[str, object], controls: list[Review]
    ) -> Review:
        if "feedback" in route:
            return controls[-1]
        if controls[2:] and controls[2].name == "selected":
            return controls[2]
        ref = DiffMean.for_model(self.model)
        if self.incumbent == Option("fixed", ref.layer, ref.strength):
            return controls[1]
        return controls[0]

    def evaluate(
        self,
        tuning: Retuning,
        evaluator: Evaluator,
        reference: Anchors,
        prompts: list[str],
        root: Path,
    ) -> list[Review]:
        runtime = tuning.correction.runtime
        reviews = []
        for name, arm in self.arms().items():
            answers: list[str] = []
            events: list[list[int]] = []
            with Monitor(root).stage(name):
                for start in range(0, len(prompts), tuning.batch):
                    stop = start + tuning.batch
                    tokens = runtime.encode(prompts[start:stop])
                    run = arm.recovery.generate(
                        tuning.correction, tokens, arm.option, 1024
                    )
                    answers.extend(runtime.decode(run.tokens))
                    events.extend(run.events)
                review = Review(
                    name, tuple(evaluator.assess(reference, answers))
                )
                reviews.append(review)
                evidence = {
                    "settings": asdict(arm),
                    "answers": answers,
                    "events": events,
                    "scores": review.report(),
                }
                (root / name / "audit.json").write_text(
                    json.dumps(evidence, ensure_ascii=False, allow_nan=False),
                    encoding="utf-8",
                )
        return reviews

    def resolve(
        self,
        route: dict[str, object],
        controls: list[Review],
        candidates: list[Review],
    ) -> dict[str, object]:
        arms = self.arms()
        labels = [r.name for r in controls]
        skipped = route.get("feedback_skipped") == "insufficient_questions"
        suffix = [] if skipped else ["feedback"]
        if (
            labels
            not in (
                ["current", "fixed", *suffix],
                ["current", "fixed", "selected", *suffix],
            )
            or [r.name for r in candidates] != list(arms)
            or skipped
            and "feedback" in route
        ):
            raise ValueError("Missing or mislabeled recovery arms")
        rule = Reselection(uncertainty=2.46 if self.extended else 2.25)
        rule.validate(controls + candidates)
        if len(controls[0].rows) < rule.minimum:
            raise ValueError("Insufficient independent recovery questions")
        checks = {
            r.name: [rule.compare(c, r) for c in controls] for r in candidates
        }
        lower_bounds = {
            name: min(
                test.gain - rule.uncertainty * test.standard_error
                for test in tests
            )
            for name, tests in checks.items()
            if not any(test.reasons for test in tests)
        }
        winner = (
            max(lower_bounds, key=lower_bounds.__getitem__)
            if lower_bounds
            else None
        )
        result = route.copy()
        retained = next(
            (r for r in candidates if r.name == winner),
            self.fallback(route, controls),
        )
        result["recovery_trial"] = {
            "winner": winner,
            "needs_review": rule.unresolved(retained),
            "policy": asdict(rule),
            "arms": {label: asdict(arm) for label, arm in arms.items()},
            "comparisons": {
                label: [asdict(c) for c in tests]
                for label, tests in checks.items()
            },
            "scores": [r.report() for r in candidates],
        }
        if winner is not None:
            result.pop("feedback", None)
            result.update(asdict(arms[winner]))
        return result
