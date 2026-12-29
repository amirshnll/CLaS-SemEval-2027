from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from itertools import groupby

from torch import Tensor

from steering.decoder import Runtime, Tokens
from steering.features import Protection
from steering.language import Detector
from steering.meaning import Anchors, Encoder
from steering.prefix import Prefix, PulseBatch
from steering.ranking import Assessment, Ranking, Setting


@dataclass(frozen=True)
class Development:
    screen: list[str]
    confirm: list[str]

    def __post_init__(self) -> None:
        items = [q.strip().casefold() for q in self.screen + self.confirm]
        if (
            min(len(self.screen), len(self.confirm)) < 2
            or not all(items)
            or len(set(items)) != len(items)
        ):
            raise ValueError(
                "Provide two disjoint sets of unique development questions"
            )


@dataclass(frozen=True)
class Grid:
    layers: tuple[int, ...]
    samples: tuple[int, ...]
    boundary: bool = False

    def settings(self) -> list[Setting]:
        if self.boundary:
            return self.combined()
        options = [
            (1.0, 4, 0.0),
            (1.5, 4, 0.0),
            (2.0, 6, 0.0),
            (1.0, 4, 1.0),
            (1.5, 4, 0.5),
            (1.5, 8, 1.0),
            (2.0, 4, 0.5),
        ]
        return [
            Setting(i, n, a, d, c)
            for i in self.layers
            for n in self.samples
            for a, d, c in options
        ]

    def combined(self) -> list[Setting]:
        n = min(32, max(self.samples))
        settings: list[Setting] = []
        for i in self.layers:
            settings.extend(
                Setting(i, n, scale, steps, mix=1.0)
                for scale in (1.5, 2.5, 3.5, 5.0)
                for steps in (1, 3)
            )
            settings.extend(
                Setting(i, n, scale, 4, 0.5, mix=0.5)
                for scale in (1.5, 2.0, 2.5, 3.0)
            )
            settings.extend(
                Setting(i, max(self.samples), scale, 4, context)
                for scale, context in [(1.0, 1.0), (1.5, 0.5)]
            )
        return settings

    @staticmethod
    def batches(
        settings: Sequence[Setting], questions: int, budget: int
    ) -> Iterator[list[Setting]]:
        if not 0 < questions <= budget:
            raise ValueError("Batch must fit at least one candidate")
        count = budget // questions
        for _, group in groupby(settings, key=lambda s: s.layer):
            rows = list(group)
            for i in range(0, len(rows), count):
                stop = i + count
                yield rows[i:stop]


@dataclass(frozen=True)
class Directions:
    source: dict[int, Tensor]
    target: dict[int, Tensor]
    protected: dict[int, Protection]
    boundary: dict[int, Tensor] = field(default_factory=dict)

    def prefix(self, setting: Setting) -> Prefix:
        i, n = setting.layer, setting.samples
        left, right = self.source[i], self.target[i]
        if len(left) < n or len(right) < n:
            raise ValueError("Insufficient aligned sentences")
        delta = (right[:n] - left[:n]).mean(0)
        if setting.mix:
            if i not in self.boundary or len(self.boundary[i]) < n:
                raise ValueError("Missing answer-start contrasts")
            delta = delta.lerp(self.boundary[i][:n].mean(0), setting.mix)
        if i in self.protected:
            delta = self.protected[i].apply(delta)
        return Prefix(i, setting.steps, delta * setting.scale, setting.context)


@dataclass(frozen=True)
class Trial:
    prompts: Tokens
    reference: Anchors
    limit: int

    @classmethod
    def prepare(
        cls,
        runtime: Runtime,
        encoder: Encoder,
        questions: list[str],
        limit: int,
    ) -> "Trial":
        tokens = runtime.encode(questions)
        ids = runtime.decoder.generate(tokens, limit)
        return cls(tokens, encoder.anchor(runtime.decode(ids)), limit)


@dataclass(frozen=True)
class Evaluator:
    encoder: Encoder
    detector: Detector
    target: str

    def assess(
        self, reference: Anchors, answers: list[str]
    ) -> list[Assessment]:
        scores = reference.compare(answers, self.encoder.encode(answers))
        return [
            Assessment(self.detector.identify(a) == self.target, s)
            for a, s in zip(answers, scores, strict=True)
        ]


@dataclass(frozen=True)
class Search:
    runtime: Runtime
    evaluator: Evaluator
    directions: Directions
    budget: int

    def rank(self, trial: Trial, settings: Sequence[Setting]) -> list[Ranking]:
        results: list[Ranking] = []
        decoder = self.runtime.decoder
        for group in Grid.batches(
            settings, len(trial.prompts.ids), self.budget
        ):
            prefixes = [self.directions.prefix(s) for s in group]
            batch = PulseBatch.expand(trial.prompts, prefixes)
            with batch.apply(decoder.layer(group[0].layer).block):
                ids = decoder.generate(batch.tokens, trial.limit)
            rows = self.evaluator.assess(
                trial.reference, self.runtime.decode(ids)
            )
            results.extend(Ranking.group(group, rows))
        return results

    def refine(
        self, trial: Trial, screened: Sequence[Ranking], depth: int
    ) -> list[Ranking]:
        finalists = Ranking.best(screened, depth)
        return self.rank(trial, [r.setting for r in finalists])
