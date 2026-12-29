import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import Tensor

from steering.adaptive import Correction, Option
from steering.baselines import DiffMean
from steering.branches import Branches, ComparisonSet
from steering.campaign import RouteBook
from steering.competition import Corpus, Model
from steering.decoder import Precision, Runtime
from steering.effects import EffectModel, Feedback
from steering.guard import Review
from steering.language import Detector
from steering.meaning import Anchors, Encoder
from steering.moments import Profiles
from steering.monitor import Monitor
from steering.pulses import Phases, Pulse
from steering.ranking import Assessment
from steering.repair import RecoveryTrial
from steering.reselection import Reselection
from steering.retuning import Retuning, Split
from steering.selection import Development, Evaluator
from steering.store import PlanStore


@dataclass(frozen=True)
class Study:
    branches: Branches
    evaluator: Evaluator
    batch: int

    def __post_init__(self) -> None:
        if self.batch < 1:
            raise ValueError("Invalid study batch")

    @staticmethod
    def outcomes(rows: list[Assessment]) -> Tensor:
        return torch.tensor(
            [
                [
                    Reselection.utility(r),
                    r.fidelity.similarity
                    - 0.25 * r.fidelity.missing_numbers
                    - float(r.fidelity.empty),
                    r.fidelity.repetition_rate,
                ]
                for r in rows
            ],
            dtype=torch.float32,
        )

    @staticmethod
    def controls(
        current: Option, fixed: Option, selected: Option | None
    ) -> dict[str, Option]:
        options = {"current": current, "fixed": fixed}
        if selected is not None and selected not in options.values():
            options["selected"] = selected
        return options

    @staticmethod
    def route(
        model: Model,
        current: Option,
        learned: EffectModel,
        reviews: list[Review],
        selected: Option | None = None,
    ) -> dict[str, object]:
        reference = DiffMean.for_model(model)
        fixed = Option("fixed", reference.layer, reference.strength)
        controls = Study.controls(current, fixed, selected)
        if [r.name for r in reviews[:-1]] != list(controls) or reviews[
            -1
        ].name in controls:
            raise ValueError(
                "Missing or mislabeled comparison for the selected route"
            )
        policy = reviews[-1]
        checks = [Reselection().decide([r, policy]) for r in reviews[:-1]]
        accepted = all(c.winner == policy.name for c in checks)
        route: dict[str, object] = {
            "option": asdict(selected or current),
            "controls": {
                label: asdict(option) for label, option in controls.items()
            },
            "comparisons": [asdict(c) for c in checks],
            "validation": [r.report() for r in reviews],
        }
        if accepted:
            route["option"] = asdict(fixed)
            route["feedback"] = learned.export()
        return route

    @staticmethod
    def save(path: Path, data: object) -> None:
        path.write_text(
            json.dumps(data, ensure_ascii=False, allow_nan=False),
            encoding="utf-8",
        )

    @torch.inference_mode()
    def intervene(
        self,
        prompts: list[str],
        anchors: Anchors,
        step: int | None,
        root: Path,
    ) -> ComparisonSet:
        runtime = self.branches.runtime
        factors = [1.0, 0.5, 1.5] if step is not None else [0.0, 1.0, 0.0, 1.0]
        width = len(factors)
        answers: list[str] = []
        eligible: list[int] = []
        features: list[Tensor] = []
        records: list[dict[str, object]] = []
        name = "phases" if step is None else f"pulse_{step}"
        with Monitor(root).stage(name):
            for start in range(0, len(prompts), self.batch):
                stop = start + self.batch
                group = prompts[start:stop]
                expanded = [q for q in group for _ in factors]
                policy = (
                    Phases()
                    if step is None
                    else Pulse(
                        step,
                        Feedback.duration,
                        torch.tensor(factors, device=runtime.device).repeat(
                            len(group)
                        ),
                    )
                )
                run = self.branches.generate(expanded, policy, 256)
                position = step or 0
                live = run.survivors(position, width)
                eligible.extend(start + i for i in live)
                if step is not None:
                    if step in run.frames:
                        features.append(run.frames[step].features.cpu())
                    else:
                        features.append(torch.zeros(len(expanded), 5))
                texts = runtime.decode(run.tokens)
                answers.extend(texts)
                observations = run.readings()
                lengths = run.lengths()
                for j, answer in enumerate(texts):
                    entry: dict[str, object] = {
                        "question": start + j // width,
                        "active": j // width in live,
                        "answer": answer,
                        "tokens": lengths[j],
                        "readings": observations[j],
                        "language": self.evaluator.detector.identify(answer),
                    }
                    if step is None:
                        entry["phase"] = ("none", "prefill", "decode", "both")[
                            j % width
                        ]
                    else:
                        entry["factor"] = factors[j % width]
                    records.append(entry)
            rows = self.evaluator.assess(anchors, answers)
            for record, row in zip(records, rows, strict=True):
                record["assessment"] = asdict(row)
            self.save(root / name / "samples.json", records)
            values = self.outcomes(rows)
            print(
                name,
                len(eligible),
                "active",
                values.reshape(-1, width, 3).mean(0).tolist(),
                flush=True,
            )
            if step is None:
                effects = values.view(-1, 4, 3)
                interaction = (
                    effects[:, 3]
                    - effects[:, 2]
                    - effects[:, 1]
                    + effects[:, 0]
                )
                self.save(
                    root / name / "interaction.json", interaction.tolist()
                )
                return ComparisonSet(torch.empty(0, 5), torch.empty(0, 2, 3))
            return ComparisonSet.matched(torch.cat(features), values, eligible)

    def validate(
        self,
        tuning: Retuning,
        current: Option,
        policy: Feedback | None,
        prompts: list[str],
        root: Path,
        selected: Option | None = None,
    ) -> list[Review]:
        answers: list[str] = []
        readings: list[list[dict[str, object]]] = []
        with Monitor(root).stage("validation"):
            raw = tuning.answers(prompts, 1024, None)
            self.save(root / "validation" / "anchors.json", raw)
            reference = self.evaluator.encoder.anchor(raw)
            fixed = self.branches.reference
            options = self.controls(
                current, Option("fixed", fixed.layer, fixed.strength), selected
            )
            reviews: list[Review] = []
            for label, option in options.items():
                texts = tuning.answers(prompts, 1024, option)
                reviews.append(
                    Review(
                        label, tuple(self.evaluator.assess(reference, texts))
                    )
                )
                self.save(root / "validation" / (label + ".json"), texts)
            if policy is None:
                return reviews
            for start in range(0, len(prompts), tuning.batch):
                stop = start + tuning.batch
                run = self.branches.generate(prompts[start:stop], policy, 1024)
                answers.extend(self.branches.runtime.decode(run.tokens))
                readings.extend(run.readings())
            self.save(
                root / "validation" / "feedback.json",
                {"answers": answers, "readings": readings},
            )
            reviews.append(
                Review(
                    "feedback",
                    tuple(self.evaluator.assess(reference, answers)),
                )
            )
        return reviews

    def run(
        self,
        tuning: Retuning,
        model: Model,
        option: Option,
        data: Development,
        root: Path,
        selected: Option | None = None,
        recovery: str | None = None,
    ) -> None:
        Split(data).validate([])
        with Monitor(root).stage("references"):
            anchors = self.evaluator.encoder.anchor(
                tuning.answers(data.screen, 256, None)
            )
        samples = [
            self.intervene(data.screen, anchors, s, root)
            for s in Feedback.steps
        ]
        self.intervene(data.screen, anchors, None, root)
        states = torch.cat([s.states for s in samples])
        effects = torch.cat([s.effects for s in samples])
        questions = torch.cat([s.groups for s in samples])
        self.save(
            root / "effects.json",
            {
                "states": states.tolist(),
                "effects": effects.tolist(),
                "questions": questions.tolist(),
            },
        )
        count = len(set(questions.tolist()))
        policy = None
        if count >= EffectModel.minimum_questions:
            with Monitor(root).stage("fit"):
                learned = EffectModel.fit(
                    ComparisonSet(states, effects, questions)
                )
                self.save(root / "parameters.json", learned.export())
                policy = Feedback(
                    EffectModel.read(
                        learned.export(), self.branches.runtime.device
                    )
                )
        reviews = self.validate(
            tuning, option, policy, data.confirm, root, selected
        )
        route: dict[str, object]
        if policy is None:
            route = {
                "option": asdict(selected or option),
                "feedback_skipped": "insufficient_questions",
                "comparisons": [],
                "validation": [r.report() for r in reviews],
            }
        else:
            route = self.route(model, option, policy.model, reviews, selected)
        route["active_questions"] = count
        if recovery:
            trial = RecoveryTrial(
                model, selected or option, extended=recovery == "extended"
            )
            with Monitor(root).stage("recovery_setup"):
                raw = json.loads(
                    (root / "validation" / "anchors.json").read_text(
                        encoding="utf-8"
                    )
                )
                reference = self.evaluator.encoder.anchor(raw)
            candidates = trial.evaluate(
                tuning,
                self.evaluator,
                reference,
                data.confirm,
                root / "recovery",
            )
            route = trial.resolve(route, reviews, candidates)
        self.save(root / "decision.json", route)
        print(
            "confirmation",
            [(r.name, r.rate, r.repetition, r.matched) for r in reviews],
            route["comparisons"],
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Model, required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--precision", type=Precision, default=Precision.BF16)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--batch", type=int, default=7)
    parser.add_argument("--selected", type=Path)
    parser.add_argument(
        "--recovery", nargs="?", const="basic", choices=("basic", "extended")
    )
    for arg in ("profiles", "plans", "routes", "screen", "confirm", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--exclude", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    model: Model = args.model
    source: str = args.source
    target: str = args.target
    key = model.identity(source, target, args.precision)
    old = RouteBook.read(
        args.routes, model, args.precision, [(source, target)]
    )
    selected = None
    routes: dict[str, dict[str, object]] = {}
    if args.selected is not None:
        chosen = RouteBook.read(
            args.selected,
            model,
            args.precision,
            [(source, target)],
            "predictive",
        )
        if chosen.feedback or chosen.recovery:
            raise ValueError("Choose a route before fitting feedback")
        selected = chosen.get(source, target)
        routes = json.loads(args.selected.read_text(encoding="utf-8"))[
            "routes"
        ]
    data = Development(
        Corpus(args.screen).lines(source), Corpus(args.confirm).lines(source)
    )
    Split(data).validate(
        [q for path in args.exclude for q in Corpus(path).lines(source)]
    )
    root: Path = args.out
    root.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda", args.device)
    with Monitor(root).stage("setup"):
        profiles = Profiles.load(args.profiles, model, args.precision, device)
        runtime = Runtime.load(
            model.value, model.revision, args.precision, device
        )
        encoder = Encoder.load(device)
        detector = Detector.load()
        plan = PlanStore(args.plans).resolve(key, device)
        correction = Correction(runtime, profiles, source, target, plan)
        tuning = Retuning(correction, encoder, detector, 2 * args.batch)
        branches = Branches(
            runtime, profiles, source, target, DiffMean.for_model(model)
        )
        study = Study(
            branches, Evaluator(encoder, detector, target), args.batch
        )
        study.save(
            root / "run.json",
            json.loads(
                json.dumps(
                    vars(args) | {"revision": model.revision}, default=str
                )
            ),
        )
    study.run(
        tuning,
        model,
        old.get(source, target),
        data,
        root,
        selected,
        args.recovery,
    )
    decision = json.loads((root / "decision.json").read_text(encoding="utf-8"))
    if key.pair in routes:
        decision["selection"] = routes[key.pair]
    routes[key.pair] = decision
    Retuning.save(root, model, args.precision, routes)


if __name__ == "__main__":
    main()
