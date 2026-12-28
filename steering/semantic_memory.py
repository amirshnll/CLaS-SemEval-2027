import re
from dataclasses import dataclass
from typing import ClassVar

import torch
from torch import Tensor
from torch.nn.functional import normalize

from steering.decoder import Runtime
from steering.meaning import Encoder, Fidelity
from steering.recurrence import Recurrence
from steering.regulation import Regulator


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
        compact: bool = False,
        regulator: Regulator | None = None,
    ) -> None:
        if batch < 1 or not 0 < threshold <= 1:
            raise ValueError("Invalid semantic memory settings")
        self.runtime = runtime
        self.encoder = encoder
        self.batch = batch
        self.threshold = threshold
        self.corroborate = corroborate
        self.compact = compact
        if regulator is not None and (not compact or len(regulator.targets) != batch):
            raise ValueError("Feedback requires compact windows for the same batch")
        self.regulator = regulator
        self.reset()

    def reset(self) -> None:
        if self.regulator is not None:
            self.regulator.reset()
        self.events: list[list[SemanticEcho]] = [[] for _ in range(self.batch)]
        self.passages: list[list[Passage]] = [[] for _ in range(self.batch)]
        self.cache: dict[str, Tensor] = {}
        self.encoded = 0
        self.reused = 0
        self.inactive = 0

    def _vectors(self, texts: list[str]) -> Tensor:
        if not self.compact:
            self.encoded += len(texts)
            return normalize(self.encoder.encode(texts).float(), dim=1)
        missing = list(dict.fromkeys(t for t in texts if t not in self.cache))
        if missing:
            fresh = normalize(self.encoder.encode(missing).float(), dim=1)
            self.cache.update(zip(missing, fresh, strict=True))
        self.encoded += len(missing)
        self.reused += len(texts) - len(missing)
        self.cache = {t: self.cache[t] for t in texts}
        return torch.stack([self.cache[t] for t in texts])

    @torch.inference_mode()
    def scan(self, history: Recurrence) -> Tensor | None:
        if not history.step or history.step % self.span:
            return None
        if len(history.tokens) != self.batch or history.tokens.size(1) < self.span:
            raise ValueError("Incompatible semantic history")
        active = history.active.tolist()
        rows = [i for i, live in enumerate(active) if live or not self.compact]
        self.inactive += self.batch - len(rows)
        if not rows:
            return None
        tokens = history.tokens[:, -self.span :]
        texts = self.runtime.decode(tokens if len(rows) == self.batch else tokens[rows])
        vectors = self._vectors(texts)
        lags = [0] * self.batch
        for i, text, vector in zip(rows, texts, vectors, strict=True):
            if not active[i]:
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
        if self.regulator is not None:
            self.regulator.observe(history, rows, texts, vectors, lags, self.span)
        return history.lag.new_tensor(lags) if any(lags) else None
