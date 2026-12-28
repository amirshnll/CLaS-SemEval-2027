import re
from dataclasses import dataclass
from typing import ClassVar

import torch
from torch import Tensor
from torch.nn.functional import normalize

from steering.decoder import Runtime
from steering.meaning import Encoder, Fidelity
from steering.recurrence import Recurrence


@dataclass(frozen=True)
class SemanticEcho:
    step: int
    lag: int
    similarity: float


@dataclass(frozen=True)
class Passage:
    step: int
    words: tuple[str, ...]
    vector: Tensor

    def comparable(self, other: "Passage") -> bool:
        return (
            min(len(self.words), len(other.words)) >= 4
            and self.words != other.words
            and Fidelity.numbers(" ".join(self.words))
            == Fidelity.numbers(" ".join(other.words))
        )


class SemanticMemory:
    span: ClassVar[int] = 24

    def __init__(
        self,
        runtime: Runtime,
        encoder: Encoder,
        batch: int,
        threshold: float = 0.955,
        *,
        corroborate: bool = False,
    ) -> None:
        if batch < 1 or not 0 < threshold <= 1:
            raise ValueError("Invalid semantic memory settings")
        self.runtime = runtime
        self.encoder = encoder
        self.batch = batch
        self.threshold = threshold
        self.corroborate = corroborate
        self.reset()

    def reset(self) -> None:
        self.events: list[list[SemanticEcho]] = [[] for _ in range(self.batch)]
        self.passages: list[list[Passage]] = [[] for _ in range(self.batch)]

    @torch.inference_mode()
    def scan(self, history: Recurrence) -> Tensor | None:
        if not history.step or history.step % self.span:
            return None
        if len(history.tokens) != self.batch or history.tokens.size(1) < self.span:
            raise ValueError("Incompatible semantic history")
        texts = self.runtime.decode(history.tokens[:, -self.span :])
        vectors = normalize(self.encoder.encode(texts).float(), dim=1)
        lags = [0] * self.batch
        for i, (text, active, vector) in enumerate(
            zip(texts, history.active.tolist(), vectors, strict=True)
        ):
            if not active:
                continue
            words = tuple(re.findall(r"\w+", text.casefold()))
            current = Passage(history.step, words, vector)
            previous = [
                item
                for item in self.passages[i]
                if 0 < current.step - item.step <= history.horizon
            ]
            self.passages[i] = [*previous, current]
            eligible = [item for item in previous if current.comparable(item)]
            if not eligible:
                continue
            scores = torch.stack([item.vector for item in eligible]) @ vector
            similarity, index = scores.max(0)
            confirmed = False
            if self.corroborate and len(eligible) >= 2:
                supported = {
                    item.words
                    for item, score in zip(eligible, scores.tolist(), strict=True)
                    if score >= self.threshold - 0.015
                }
                confirmed = len(supported) >= 2
            if similarity >= self.threshold or confirmed:
                lag = current.step - eligible[int(index)].step
                lags[i] = lag
                self.events[i].append(
                    SemanticEcho(history.step, lag, float(similarity))
                )
        return history.lag.new_tensor(lags) if any(lags) else None
