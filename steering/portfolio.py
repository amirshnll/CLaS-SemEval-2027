import json
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor

from steering.adaptive import Option
from steering.competition import Corpus, Model
from steering.decoder import Precision
from steering.meaning import Encoder, Fidelity
from steering.response_effect import Observation
from steering.routing import Pair, Selection


@dataclass(frozen=True)
class Prompt:
    source: str
    target: str
    text: str

    @property
    def pair(self) -> Pair:
        return self.source, self.target


@dataclass(frozen=True)
class Decision:
    option: Option
    scores: tuple[float, ...]


@dataclass(frozen=True)
class Portfolio:
    model: Model
    options: tuple[Option, ...]
    evidence: dict[Pair, Tensor]
    examples: dict[str, Tensor]
    excluded: frozenset[str]

    @classmethod
    def load(
        cls,
        model: Model,
        precision: Precision,
        path: Path,
        folder: Path,
        encoder: Encoder,
    ) -> "Portfolio":
        data = json.loads(path.read_text(encoding="utf-8"))
        stamp = (
            data
            if "precision" in data
            else json.loads(
                path.with_name("run.json").read_text(encoding="utf-8")
            )
        )
        if (
            model not in (Model.AYA, Model.LLAMA)
            or stamp["precision"] != precision
            or any(
                x["model"] != model.value or x["revision"] != model.revision
                for x in (stamp, data)
            )
        ):
            raise ValueError("Mismatched steering calibration")
        options = tuple(
            o for o in Selection.grid(model, 0) if o.method == "stream"
        )
        corpus = Corpus(folder)
        evidence: dict[Pair, Tensor] = {}
        examples: dict[str, Tensor] = {}
        excluded: set[str] = set()
        for name, record in data["routes"].items():
            s, t = name.split("_to_")
            if s == t:
                raise ValueError("Expected distinct languages")
            if s not in examples:
                questions = corpus.lines(s)
                excluded.update(Observation.fingerprint(q) for q in questions)
                examples[s] = encoder.encode(questions)
            table = {r["name"]: r["rows"] for r in record["screen"]}
            if len(table) != len(record["screen"]) or any(
                o.name not in table or len(table[o.name]) != len(examples[s])
                for o in options
            ):
                raise ValueError("Incomplete paired calibration")
            rows = []
            for option in options:
                scores = []
                for sample in table[option.name]:
                    f = Fidelity(**sample["fidelity"])
                    if (
                        type(sample["hit"]) is not bool
                        or not abs(f.similarity) <= 1.0 + 1e-6
                        or not 0 <= f.repetition_rate <= 1
                    ):
                        raise ValueError("Invalid pair calibration")
                    scores.append(
                        0.0
                        if f.empty
                        else 0.55 * sample["hit"] + 0.45 * f.value
                    )
                rows.append(scores)
            evidence[s, t] = examples[s].new_tensor(rows)
        if not evidence:
            raise ValueError("Empty steering calibration")
        return cls(model, options, evidence, examples, frozenset(excluded))

    def select(self, prompts: list[Prompt], queries: Tensor) -> list[Decision]:
        if (
            queries.ndim != 2
            or len(queries) != len(prompts)
            or not torch.isfinite(queries).all()
        ):
            raise ValueError("Expected one finite embedding per question")
        result = []
        for prompt, query in zip(prompts, queries, strict=True):
            if prompt.pair not in self.evidence:
                raise ValueError("Uncalibrated language pair")
            if Observation.fingerprint(prompt.text) in self.excluded:
                raise ValueError("Training and evaluation overlap")
            rows = self.evidence[prompt.pair]
            weights = torch.softmax(
                (self.examples[prompt.source] @ query) / 0.07, 0
            )
            scores = 0.65 * rows.mean(1) + 0.35 * (rows @ weights)
            result.append(
                Decision(
                    self.options[int(scores.argmax())], tuple(scores.tolist())
                )
            )
        return result
