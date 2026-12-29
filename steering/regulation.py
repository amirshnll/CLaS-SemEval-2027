from dataclasses import dataclass
from math import isfinite

import torch
from torch import Tensor
from torch.nn.functional import cosine_similarity

from steering.answer_model import Expectation
from steering.language import Detector
from steering.meaning import Fidelity
from steering.recurrence import Recurrence


@dataclass(frozen=True)
class Adjustment:
    scale: float = 1.0
    mix: float = 0.0


@dataclass(frozen=True)
class Trial:
    step: int
    score: Expectation
    utility: float
    before: Adjustment
    after: Adjustment
    rollback: bool

    @staticmethod
    def propose(score: Expectation) -> Adjustment:
        drift = max(0.0, 0.6 - score.language)
        pressure = max(
            score.repetition - 0.15,
            0.65 - score.relevance,
            0.55 - score.fluency,
            0.0,
        )
        if drift:
            return Adjustment(
                1.0 + min(0.2, 0.4 * drift) * (1.0 - pressure),
                min(0.2, 0.5 * drift),
            )
        return Adjustment(1.0 - min(0.25, 0.5 * pressure))

    @classmethod
    def decide(
        cls, step: int, score: Expectation, previous: "Trial | None"
    ) -> "Trial":
        if step <= (previous.step if previous else 0) or not all(
            isfinite(x) and 0 <= x <= 1
            for x in (
                score.relevance,
                score.fluency,
                score.language,
                score.repetition,
            )
        ):
            raise ValueError("Invalid response observation")
        before = previous.after if previous else Adjustment()
        after = cls.propose(score)
        rollback = False
        if previous and before != Adjustment() and not previous.rollback:
            reference = previous.score
            rollback = (
                score.quality < previous.utility - 0.02
                or score.relevance < reference.relevance - 0.04
                or score.fluency < reference.fluency - 0.1
                or score.language < reference.language - 0.04
            )
            if rollback:
                after = (
                    previous.before
                    if previous.before != before
                    else Adjustment()
                )
        return cls(step, score, score.quality, before, after, rollback)


class Regulator:
    def __init__(
        self,
        targets: tuple[str, ...],
        questions: Tensor,
        estimates: list[Expectation],
        detector: Detector,
    ) -> None:
        if (
            not targets
            or len(targets) != len(estimates)
            or questions.ndim != 2
            or len(questions) != len(targets)
        ):
            raise ValueError("Expected one question and estimate per target")
        self.targets = targets
        self.questions = questions.float()
        self.estimates = estimates
        self.detector = detector
        self.scale = self.questions.new_ones(len(targets))
        self.mix = torch.zeros_like(self.scale)
        self.reset()

    def reset(self) -> None:
        self.trials: list[list[Trial]] = [[] for _ in self.targets]
        self.scale.fill_(1)
        self.mix.zero_()

    def _score(
        self, row: int, text: str, meaning: float, repeats: float, echo: bool
    ) -> Expectation:
        prior = self.estimates[row]
        language = max(0.6, prior.language)
        if sum(c.isalpha() for c in text) >= 10:
            detected = self.detector.identify(text)
            if detected != "unk":
                correct = detected == self.targets[row]
                language = 0.25 * prior.language + 0.75 * float(correct)
        overlap = Fidelity.repetition(text)
        if not repeats and not echo:
            overlap *= 0.5
        repetition = max(repeats, overlap, 0.3 if echo else 0.0)
        fluency = 0.35 * prior.fluency + 0.65 * (1 - repetition)
        relevance = 0.25 * prior.relevance + 0.75 * meaning
        return Expectation(relevance, fluency, language, repetition)

    def observe(
        self,
        history: Recurrence,
        rows: list[int],
        texts: list[str],
        vectors: Tensor,
        lags: list[int],
        span: int,
    ) -> None:
        if (
            len(history.active) != len(self.targets)
            or len(history.matches) < span
        ):
            raise ValueError("Incomplete observation window")
        similarity = cosine_similarity(
            self.questions[rows], vectors, dim=1
        ).clamp(0, 1)
        recent = torch.stack(history.matches[-span:]).gt(0).float().mean(0)
        readings = torch.stack((similarity, recent[rows]), 1).tolist()
        settings = []
        for i, text, (meaning, repeats) in zip(
            rows, texts, readings, strict=True
        ):
            scores = self._score(i, text, meaning, repeats, lags[i] > 0)
            log = self.trials[i]
            trial = Trial.decide(
                history.step, scores, log[-1] if log else None
            )
            log.append(trial)
            settings.append((trial.after.scale, trial.after.mix))
        values = self.scale.new_tensor(settings)
        self.scale[rows] = values[:, 0]
        self.mix[rows] = values[:, 1]
