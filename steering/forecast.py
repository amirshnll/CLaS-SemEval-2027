import re
from dataclasses import asdict, dataclass
from hashlib import sha256

import torch

from steering.departure import ExitModel
from steering.exit_control import ExitPolicy
from steering.store import Identity


@dataclass(frozen=True)
class Forecast:
    identity: Identity
    policy: ExitPolicy
    questions: tuple[str, ...]
    prior: float
    probe: dict[str, object]

    @classmethod
    def read(cls, record: dict[str, object], key: Identity) -> "Forecast":
        settings = record.get("policy")
        data = record.get("forecast")
        if (
            not isinstance(data, dict)
            or not isinstance(settings, dict)
            or set(record) != {"policy", "forecast"}
        ):
            raise ValueError("Invalid forecast route")
        if any(
            data.get(field) != value for field, value in asdict(key).items()
        ):
            raise ValueError(
                "Wrong language pair, precision or model for forecast"
            )
        questions = data.get("questions")
        prior = data.get("prior")
        probe = data.get("probe")
        if (
            not isinstance(questions, list)
            or len(questions) < 28
            or not all(
                isinstance(q, str) and re.fullmatch("[0-9a-f]{64}", q)
                for q in questions
            )
            or len(set(questions)) != len(questions)
            or not isinstance(prior, (float, int))
            or not 0 < prior < 1
            or not isinstance(probe, dict)
            or set(settings) - {"early", "preview", "filtered", "horizon"}
            != {"floor", "low", "high"}
            or not all(
                type(settings[k]) in {int, float}
                for k in ("floor", "low", "high")
            )
        ):
            raise ValueError("Incomplete forecast data")
        model = ExitModel.read(probe, torch.device("cpu"))
        return cls(
            key,
            ExitPolicy(**settings),
            tuple(questions),
            prior,
            model.export(),
        )

    def build(
        self, device: torch.device, size: int, questions: list[str]
    ) -> ExitModel:
        if self.probe["size"] != size:
            raise ValueError("Forecast vocabulary does not match tokenizer")
        keys = {
            sha256(" ".join(q.casefold().split()).encode()).hexdigest()
            for q in questions
        }
        if keys.intersection(self.questions):
            raise ValueError("Forecast data and evaluation questions overlap")
        return ExitModel.read(self.probe, device)
