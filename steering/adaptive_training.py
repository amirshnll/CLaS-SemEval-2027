from collections.abc import Mapping
from dataclasses import replace

from steering.adaptive import Option
from steering.impact_pairs import Pair
from steering.impact_plan import ImpactPlan
from steering.impact_training import GradedAnswer
from steering.joint_effect import Adaptation, Label
from steering.joint_policy import Outcome, PromptStudy, PromptTrial
from steering.meaning import Encoder
from steering.refinement import Refinement
from steering.response_effect import Observation


class AdaptiveTraining:
    def __init__(
        self,
        base: ImpactPlan,
        options: tuple[Option, ...],
        languages: Mapping[str, tuple[bool, bool]],
    ) -> None:
        if (
            not options
            or options[0] != base.option
            or len(set(options)) != len(options)
            or any(row.question not in languages for row in base.rows)
        ):
            raise ValueError("Missing or incompatible reference measurements")
        self.base = base
        self.options = options
        self.allowed = set(base.questions)
        self.labels = [
            Label(base.option, row, *languages[row.question])
            for row in base.rows
        ]
        self.prompts: dict[str, str] = {}
        self.scores: dict[str, dict[Option, Outcome | None]] = {}

    def add(
        self,
        option: Option,
        pair: Pair,
        before: GradedAnswer,
        after: GradedAnswer,
    ) -> None:
        key = Observation.fingerprint(pair.question)
        if (
            key not in self.allowed
            or option not in self.options
            or self.prompts.get(key, pair.question) != pair.question
            or option in self.scores.get(key, {})
            or (before.text, after.text) != (pair.control, pair.treatment)
            or pair.point.applied
            or pair.point.step < 0
            or (before.text != after.text and not pair.point.step)
        ):
            raise ValueError("Unexpected calibration pair or unaligned grades")
        outcome = None
        if before.relevance is not None and before.fluency is not None:
            f = before.assessment.fidelity
            outcome = Outcome(
                before.relevance / 2,
                before.fluency / 2,
                f.similarity,
                float(before.assessment.hit),
                f.repetition_rate,
            )
            if (
                option != self.base.option
                and before.text != after.text
                and after.relevance is not None
                and after.fluency is not None
            ):
                row = Observation.paired(
                    pair.question,
                    pair.point,
                    before.assessment,
                    after.assessment,
                    after.relevance - before.relevance,
                    after.fluency - before.fluency,
                )
                self.labels.append(
                    Label(
                        option,
                        row,
                        before.assessment.hit,
                        after.assessment.hit,
                    )
                )
        self.prompts[key] = pair.question
        self.scores.setdefault(key, {})[option] = outcome

    def fit(
        self, encoder: Encoder, *, topics: Mapping[str, str] | None = None
    ) -> ImpactPlan:
        matched = []
        for key, results in self.scores.items():
            if len(results) != len(self.options):
                raise ValueError("Incomplete set of steering actions")
            valid = tuple(
                v
                for option in self.options
                if (v := results[option]) is not None
            )
            if len(valid) == len(self.options):
                matched.append((key, valid))
        if not matched:
            raise ValueError("No complete quality measurements")
        vectors = encoder.encode([self.prompts[key] for key, _ in matched])
        trials = tuple(
            PromptTrial(key, tuple(x), scores)
            for (key, scores), x in zip(matched, vectors.tolist(), strict=True)
        )
        adaptation = Adaptation(
            PromptStudy(self.options, trials), tuple(self.labels)
        )
        refinement = (
            self.base.refinement
            if topics is None
            else Refinement.fit(adaptation.study, topics)
        )
        return replace(
            self.base, adaptation=adaptation, horizon=8, refinement=refinement
        )
