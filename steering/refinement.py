from collections.abc import Mapping
from dataclasses import astuple, dataclass, field
from random import Random

import torch

from steering.joint_policy import FluencyPolicy, PromptStudy
from steering.semantic_policy import SemanticPolicy


@dataclass(frozen=True)
class Refinement:
    fluency: FluencyPolicy = field(default_factory=FluencyPolicy)
    semantic: SemanticPolicy = field(default_factory=SemanticPolicy)

    @classmethod
    def fit(
        cls, study: PromptStudy, topics: Mapping[str, str]
    ) -> "Refinement":
        if not all(topics.get(r.question) for r in study.trials):
            raise ValueError("Missing topic for a training question")
        groups = sorted({topics[r.question] for r in study.trials})
        if len(groups) < 5:
            raise ValueError("Expected at least five distinct training topics")
        Random(77).shuffle(groups)
        numerator = torch.zeros(
            len(astuple(FluencyPolicy())), dtype=torch.float64
        )
        denominator = torch.zeros_like(numerator)
        for i in range(5):
            held_out = set(groups[i::5])
            train = tuple(
                r for r in study.trials if topics[r.question] not in held_out
            )
            valid = [r for r in study.trials if topics[r.question] in held_out]
            model = PromptStudy(study.options, train).fit(torch.device("cpu"))
            predictions = model.choose(
                torch.tensor([r.features for r in valid], dtype=torch.float32)
            )
            predicted = torch.tensor(
                [[astuple(o) for o in r.estimates] for r in predictions],
                dtype=torch.float64,
            )
            observed = torch.tensor(
                [[astuple(o) for o in r.outcomes] for r in valid],
                dtype=torch.float64,
            )
            change = predicted - model.base
            numerator += (change * (observed - model.base)).sum((0, 1))
            denominator += change.square().sum((0, 1))
        reliability = numerator / denominator.clamp_min(1e-8)
        weights = (reliability * 5).round().clamp(1, 3) / 5
        return cls(FluencyPolicy(*weights.tolist()))

    @classmethod
    def read(cls, record: object) -> "Refinement | None":
        if record is None:
            return None
        if (
            not isinstance(record, dict)
            or set(record) != {"fluency", "semantic"}
            or not isinstance(record["fluency"], dict)
            or not isinstance(record["semantic"], dict)
        ):
            raise ValueError("Invalid adaptive refinement")
        try:
            return cls(
                FluencyPolicy(**record["fluency"]),
                SemanticPolicy(**record["semantic"]),
            )
        except TypeError as error:
            raise ValueError("Invalid adaptive refinement") from error
