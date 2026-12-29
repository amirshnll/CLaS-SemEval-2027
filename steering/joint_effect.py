import re
from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite

import torch
from torch import Tensor

from steering.adaptive import Option
from steering.impact import ImpactProbe
from steering.joint_policy import Outcome, PromptStudy, PromptTrial
from steering.response_effect import Estimate, Observation, ResponseEffect


@dataclass(frozen=True)
class Label:
    option: Option
    observation: Observation
    before: bool
    after: bool

    def __post_init__(self) -> None:
        row = self.observation
        if (
            type(self.before) is not bool
            or type(self.after) is not bool
            or not re.fullmatch("[0-9a-f]{64}", row.question)
            or len(row.features) != len(ImpactProbe.fields)
            or len(row.effects) != 5
            or not all(isfinite(x) for x in (*row.features, *row.effects))
            or any(abs(x) > 2 for x in row.effects[:3])
            or abs(row.effects[3]) > 1
            or row.effects[4] not in (0.0, 1.0)
        ):
            raise ValueError("Invalid intervention or language labels")


@dataclass(frozen=True)
class JointEstimate:
    effects: Tensor
    supported: Tensor

    def allow(self) -> Tensor:
        before, after = self.effects[:, 5:].unbind(1)
        quality = Estimate(self.effects[:, :5], self.supported)
        return quality.allow() & after.ge(before) & after.ge(0.6)


@dataclass(frozen=True)
class JointEffect:
    reference: ResponseEffect
    options: tuple[Option, ...]
    actions: Tensor
    states: Tensor
    targets: Tensor

    def estimate(
        self, features: Tensor, options: Sequence[Option]
    ) -> JointEstimate:
        if (
            features.shape != (len(options), len(self.reference.center))
            or not torch.isfinite(features).all()
        ):
            raise ValueError("Mismatched intervention features")
        actions = self.actions.new_tensor(
            [self.options.index(o) for o in options]
        )
        z = (features.float() - self.reference.center) / self.reference.scale
        distances = (z[:, None] - self.states).square().mean(2)
        distances.masked_fill_(actions[:, None] != self.actions, torch.inf)
        nearest = distances.argsort(dim=1, stable=True)[
            :, : self.reference.neighbors
        ]
        radius = distances.gather(1, nearest)[:, -1]
        supported = (radius <= 2.0) & (z.abs().amax(1) <= 3.0)
        predictions = self.targets[nearest].mean(1)
        return JointEstimate(
            predictions.masked_fill(~supported[:, None], 0.0), supported
        )


@dataclass(frozen=True)
class Adaptation:
    study: PromptStudy
    labels: tuple[Label, ...]

    def __post_init__(self) -> None:
        if (
            len(self.labels) < ResponseEffect.neighbors
            or any(r.option not in self.study.options for r in self.labels)
            or len({(r.observation.question, r.option) for r in self.labels})
            != len(self.labels)
        ):
            raise ValueError(
                "Expected distinct measured question and action pairs"
            )

    def validate(
        self,
        option: Option,
        questions: tuple[str, ...],
        rows: tuple[Observation, ...],
    ) -> None:
        known = set(questions)
        if (
            option != self.study.options[0]
            or any(r.question not in known for r in self.study.trials)
            or any(r.observation.question not in known for r in self.labels)
            or tuple(r.observation for r in self.labels if r.option == option)
            != rows
        ):
            raise ValueError(
                "Calibration settings and training population disagree"
            )

    def effects(self, reference: ResponseEffect) -> JointEffect:
        x = reference.center.new_tensor(
            [r.observation.features for r in self.labels]
        )
        states = (x - reference.center) / reference.scale
        targets = reference.center.new_tensor(
            [
                (*r.observation.effects, float(r.before), float(r.after))
                for r in self.labels
            ]
        )
        actions = torch.tensor(
            [self.study.options.index(r.option) for r in self.labels],
            device=x.device,
        )
        return JointEffect(
            reference, self.study.options, actions, states, targets
        )

    @classmethod
    def read(cls, record: object) -> "Adaptation":
        if not isinstance(record, dict):
            raise TypeError("Missing adaptive calibration")
        try:
            study = record["study"]
            options = tuple(Option(**row) for row in study["options"])
            trials = tuple(
                PromptTrial(
                    row["question"],
                    tuple(row["features"]),
                    tuple(Outcome(**o) for o in row["outcomes"]),
                )
                for row in study["trials"]
            )
            labels = []
            for row in record["labels"]:
                item = row["observation"]
                observation = Observation(
                    item["question"],
                    tuple(item["features"]),
                    tuple(item["effects"]),
                )
                labels.append(
                    Label(
                        Option(**row["option"]),
                        observation,
                        row["before"],
                        row["after"],
                    )
                )
            return cls(PromptStudy(options, trials), tuple(labels))
        except (KeyError, TypeError) as error:
            raise ValueError("Malformed adaptive calibration") from error
