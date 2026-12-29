from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn.functional import normalize

from steering.counterfactual import Forecast
from steering.language import Detector
from steering.meaning import Fidelity
from steering.semantic_memory import SemanticMemory


@dataclass(frozen=True)
class Reading:
    meaning: float
    echo: float
    language: str


@dataclass(frozen=True)
class Comparison:
    control: Reading
    treatment: Reading
    lost_numbers: bool

    def protected(self, forecast: Forecast, target: str) -> bool:
        a, b = forecast.control, forecast.treatment
        return not (
            self.lost_numbers
            or self.treatment.language != target
            or self.treatment.meaning < self.control.meaning - 0.01
            or (
                self.treatment.echo >= 0.955
                and self.treatment.echo > self.control.echo + 0.01
            )
            or len(b.tokens) < len(a.tokens)
            or (b.ended and not a.ended)
        )

    def allows(
        self, forecast: Forecast, target: str, *, semantic: bool
    ) -> bool:
        a, b = forecast.control, forecast.treatment
        if not self.protected(forecast, target):
            return False
        if semantic:
            return (
                b.matches <= a.matches
                and self.treatment.echo < self.control.echo - 0.01
            )
        return forecast.improves


@dataclass(frozen=True)
class FutureGuard:
    memory: SemanticMemory
    detector: Detector
    questions: list[str]
    vectors: Tensor
    full_window: bool = False

    def __post_init__(self) -> None:
        if len(self.questions) != self.memory.batch or len(
            self.vectors
        ) != len(self.questions):
            raise ValueError("Missing question embeddings")

    @torch.inference_mode()
    def compare(
        self, row: int, step: int, prefix: Tensor, forecast: Forecast
    ) -> Comparison:
        paths = (forecast.control.tokens, forecast.treatment.tokens)
        span = self.memory.span
        length = min(len(ids) for ids in paths)
        if not self.full_window:
            length = min(span, length)
        overlap = span - length
        shared = prefix[-overlap:] if length < span else prefix[:0]
        suffixes = torch.stack(
            [prefix.new_tensor(ids[:length]) for ids in paths]
        )
        windows = torch.cat((shared.expand(2, -1), suffixes), 1)
        texts = self.memory.runtime.decode(windows)
        context = torch.cat((prefix[-32:].expand(2, -1), suffixes), 1)
        languages = self.memory.runtime.decode(context)
        vectors = normalize(self.memory.encoder.encode(texts).float(), dim=1)
        meanings = vectors @ self.vectors[row].float()
        past = [
            p.vector
            for p in self.memory.passages[row]
            if p.step <= step - len(shared)
        ]
        similarity = (
            (vectors @ torch.stack(past).T).amax(1)
            if past
            else vectors.new_zeros(2)
        )
        readings = [
            Reading(m, s, self.detector.identify(t))
            for m, s, t in zip(
                meanings.tolist(), similarity.tolist(), languages, strict=True
            )
        ]
        required = Fidelity.numbers(self.questions[row]) & Fidelity.numbers(
            texts[0]
        )
        return Comparison(
            readings[0],
            readings[1],
            bool(required - Fidelity.numbers(texts[1])),
        )
