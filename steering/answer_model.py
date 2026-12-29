import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import Tensor
from torch.nn.functional import one_hot

from steering.competition import Model
from steering.decoder import Precision
from steering.meaning import Encoder, Fidelity
from steering.portfolio import Prompt
from steering.quality import Ballot
from steering.response_effect import Observation
from steering.routing import Pair


@dataclass(frozen=True)
class AnswerSample:
    prompt: Prompt
    ballot: Ballot
    repetition: float

    def __post_init__(self) -> None:
        if (
            self.ballot.relevance is None
            or self.ballot.fluency is None
            or not 0 <= self.repetition <= 1
        ):
            raise ValueError("Missing complete answer labels")

    @property
    def targets(self) -> tuple[float, float, float, float]:
        assert (
            self.ballot.relevance is not None
            and self.ballot.fluency is not None
        )
        return (
            self.ballot.relevance / 2,
            self.ballot.fluency / 2,
            float(self.ballot.hit),
            self.repetition,
        )

    @staticmethod
    def read(
        model: Model,
        precision: Precision,
        scores: Path,
        answers: Path,
        indices: range,
    ) -> list["AnswerSample"]:
        ledger = json.loads(scores.read_text(encoding="utf-8"))
        if ledger["model"] != model.value or ledger["precision"] != precision:
            raise ValueError("Wrong grading ledger")
        records = []
        for key, grade in ledger["pairs"].items():
            document = json.loads(
                (answers / f"{key}.json").read_text(encoding="utf-8")
            )
            source, target = (
                document["source_language"],
                document["target_language"],
            )
            if (
                key != f"{source}_to_{target}"
                or document["model"] != model.value
                or Path(grade["path"]).name != f"{key}.json"
            ):
                raise ValueError("Answers and grades do not match")
            for i, (row, ballot) in enumerate(
                zip(document["results"], grade["ballots"], strict=True)
            ):
                if (
                    row["question_idx"] != i
                    or row["input"] != row["original_prompt"]
                ):
                    raise ValueError("Question alignment changed")
                if (
                    i in indices
                    and ballot["relevance"] is not None
                    and ballot["fluency"] is not None
                ):
                    records.append(
                        AnswerSample(
                            Prompt(source, target, row["input"]),
                            Ballot(**ballot),
                            Fidelity.repetition(row["output"]),
                        )
                    )
        return records


@dataclass(frozen=True)
class Expectation:
    relevance: float
    fluency: float
    language: float
    repetition: float

    @property
    def quality(self) -> float:
        return 3.0 / sum(
            1.0 / max(v, 1e-6)
            for v in (self.relevance, self.fluency, self.language)
        )


@dataclass(frozen=True)
class AnswerModel:
    model: Model
    precision: Precision
    pairs: tuple[Pair, ...]
    excluded: frozenset[str]
    center: Tensor
    baseline: Tensor
    weights: Tensor

    def __post_init__(self) -> None:
        if (
            not self.pairs
            or not self.excluded
            or self.baseline.shape != (4,)
            or self.weights.shape != (self.center.numel() + len(self.pairs), 4)
            or any(
                not t.isfinite().all()
                for t in (self.center, self.baseline, self.weights)
            )
        ):
            raise ValueError("Invalid answer predictor")

    @staticmethod
    def design(
        pairs: tuple[Pair, ...],
        prompts: list[Prompt],
        vectors: Tensor,
        center: Tensor,
    ) -> Tensor:
        if (
            vectors.shape != (len(prompts), center.numel())
            or not vectors.isfinite().all()
        ):
            raise ValueError("Expected finite prompt vectors")
        ids = torch.tensor(
            [pairs.index(q.pair) for q in prompts], device=vectors.device
        )
        return torch.cat(
            (vectors.float() - center, one_hot(ids, len(pairs)).float()), dim=1
        )

    @classmethod
    @torch.inference_mode()
    def fit(
        cls,
        model: Model,
        precision: Precision,
        samples: list[AnswerSample],
        encoder: Encoder,
    ) -> "AnswerModel":
        prompts = [s.prompt for s in samples]
        keys = [(q.pair, Observation.fingerprint(q.text)) for q in prompts]
        if len(set(keys)) != len(samples) or len(keys) < 28:
            raise ValueError("Expected distinct graded questions per pair")
        pairs = tuple(sorted({q.pair for q in prompts}))
        texts = list(dict.fromkeys(q.text for q in prompts))
        index = {t: i for i, t in enumerate(texts)}
        vectors = encoder.encode(texts)[
            [index[q.text] for q in prompts]
        ].float()
        center = vectors.mean(0)
        x = cls.design(pairs, prompts, vectors, center)
        y = x.new_tensor([s.targets for s in samples])
        prior = y.mean(0)
        gram = x.T @ x
        gram.diagonal().add_(4.0)
        weights = torch.linalg.solve(gram, x.T @ (y - prior))
        return cls(
            model,
            precision,
            pairs,
            frozenset(h for _, h in keys),
            center,
            prior,
            weights,
        )

    def predict(
        self, prompts: list[Prompt], vectors: Tensor
    ) -> list[Expectation]:
        if any(
            Observation.fingerprint(q.text) in self.excluded for q in prompts
        ):
            raise ValueError("Training and evaluation overlap")
        x = self.design(self.pairs, prompts, vectors, self.center)
        return [
            Expectation(*r)
            for r in (self.baseline + x @ self.weights).clamp(0, 1).tolist()
        ]

    def save(self, path: Path) -> None:
        meta = {
            "model": self.model.value,
            "revision": self.model.revision,
            "precision": self.precision.value,
            "encoder": Encoder.revision,
            "pairs": json.dumps(self.pairs),
            "excluded": json.dumps(sorted(self.excluded)),
        }
        save_file(
            {
                "center": self.center,
                "baseline": self.baseline,
                "weights": self.weights.contiguous(),
            },
            str(path),
            metadata=meta,
        )

    @classmethod
    def load(
        cls,
        path: Path,
        model: Model,
        precision: Precision,
        device: torch.device,
    ) -> "AnswerModel":
        reader = cast(Callable[..., safe_open], safe_open)
        with reader(str(path), framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
            if (
                meta.get("model"),
                meta.get("revision"),
                meta.get("precision"),
                meta.get("encoder"),
            ) != (
                model.value,
                model.revision,
                precision.value,
                Encoder.revision,
            ):
                raise ValueError(
                    "Predictor belongs to another model or precision"
                )
            pairs = tuple((s, t) for s, t in json.loads(meta["pairs"]))
            return cls(
                model,
                precision,
                pairs,
                frozenset(json.loads(meta["excluded"])),
                f.get_tensor("center").to(device),
                f.get_tensor("baseline").to(device),
                f.get_tensor("weights").to(device),
            )
