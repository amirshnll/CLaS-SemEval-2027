from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from itertools import groupby

from torch import Tensor

from steering.competition import Corpus
from steering.decoder import Runtime, Tokens
from steering.features import Protection
from steering.language import Detector
from steering.meaning import Encoder, Fidelity
from steering.pooling import ResidualPool
from steering.prefix import PulseBatch
from steering.ranking import Assessment, Ranking, Setting
from steering.selection import Directions, Trial


@dataclass(frozen=True)
class Centers:
    pooled: dict[str, dict[int, Tensor]]
    boundary: dict[str, dict[int, Tensor]]
    protected: dict[int, Protection]

    @classmethod
    def collect(
        cls,
        runtime: Runtime,
        train: Corpus,
        codes: Sequence[str],
        layers: list[int],
        samples: int,
        contrasts: tuple[Tokens, Tokens],
    ) -> "Centers":
        pooled: dict[str, dict[int, Tensor]] = {}
        boundary: dict[str, dict[int, Tensor]] = {}
        decoder = runtime.decoder
        a, b = (ResidualPool.collect(decoder, t, layers) for t in contrasts)
        protected = {i: Protection.fit(a[i] - b[i], 4) for i in layers}
        for code in codes:
            lines = train.lines(code)[:samples]
            if len(lines) != samples:
                raise ValueError(f"Too few parallel sentences for {code}")
            pooled[code] = ResidualPool.collect(
                decoder, runtime.encode(lines, False), layers
            )
            boundary[code] = ResidualPool.collect(
                decoder, runtime.encode(lines), layers, last=True
            )
        return cls(pooled, boundary, protected)

    def direction(self, source: str, target: str) -> Directions:
        if source == target:
            raise ValueError("Select different source and target languages")
        shift = {
            i: self.boundary[target][i] - data
            for i, data in self.boundary[source].items()
        }
        return Directions(
            self.pooled[source], self.pooled[target], self.protected, shift
        )


@dataclass(frozen=True)
class Candidate:
    target: str
    setting: Setting


@dataclass(frozen=True)
class Sweep:
    runtime: Runtime
    centers: Centers
    detector: Detector
    encoder: Encoder
    budget: int = 56

    @staticmethod
    def batches(
        items: Sequence[Candidate], questions: int, budget: int
    ) -> Iterator[list[Candidate]]:
        if not 0 < questions <= budget:
            raise ValueError("Batch must fit one candidate")
        width = budget // questions

        def layer(candidate: Candidate) -> int:
            return candidate.setting.layer

        for _, group in groupby(sorted(items, key=layer), key=layer):
            rows = list(group)
            for i in range(0, len(rows), width):
                stop = i + width
                yield rows[i:stop]

    @staticmethod
    def split(
        candidates: Sequence[Candidate],
        labels: list[str],
        fidelity: list[Fidelity],
    ) -> dict[str, list[Ranking]]:
        width = len(candidates)
        if not width or not labels or len(labels) % width:
            raise ValueError("Incomplete multilingual batch")
        assessed = [
            Assessment(label == candidates[i % width].target, score)
            for i, (label, score) in enumerate(
                zip(labels, fidelity, strict=True)
            )
        ]
        results: dict[str, list[Ranking]] = {}
        for candidate, ranking in zip(
            candidates,
            Ranking.group([c.setting for c in candidates], assessed),
            strict=True,
        ):
            results.setdefault(candidate.target, []).append(ranking)
        return results

    def answers(
        self, source: str, tokens: Tokens, group: list[Candidate], limit: int
    ) -> list[str]:
        decoder = self.runtime.decoder
        choices = [
            self.centers.direction(source, c.target).prefix(c.setting)
            for c in group
        ]
        batch = PulseBatch.expand(tokens, choices)
        with batch.apply(decoder.layer(choices[0].layer).block):
            ids = decoder.generate(batch.tokens, limit)
        return self.runtime.decode(ids)

    def rank(
        self, source: str, trial: Trial, items: Sequence[Candidate]
    ) -> dict[str, list[Ranking]]:
        results: dict[str, list[Ranking]] = {}
        for group in self.batches(items, len(trial.prompts.ids), self.budget):
            texts = self.answers(source, trial.prompts, group, trial.limit)
            fidelity = trial.reference.compare(
                texts, self.encoder.encode(texts)
            )
            labels = [self.detector.identify(t) for t in texts]
            for code, rows in self.split(group, labels, fidelity).items():
                results.setdefault(code, []).extend(rows)
        return results
