from dataclasses import asdict, dataclass

import torch
from torch import Tensor

from steering.continuity import Continuity
from steering.counterfactual import Forecast
from steering.future_guard import Comparison, FutureGuard
from steering.joint_effect import JointEffect
from steering.joint_policy import Choice
from steering.recurrence import Recurrence
from steering.semantic_policy import SemanticPolicy
from steering.window import AdaptiveProbe, Window


@dataclass(frozen=True)
class Attempt:
    step: int
    semantic: bool
    forecast: Forecast | None
    comparison: Comparison | None
    effects: tuple[float, ...] | None
    supported: bool
    approved: bool
    applied: bool


class GuidedProbe(AdaptiveProbe):
    def __init__(
        self,
        mask: Tensor,
        effects: JointEffect | None,
        choices: list[Choice],
        guard: FutureGuard,
        target: str | tuple[str, ...],
        *,
        policy: SemanticPolicy | None = None,
        interval: int | None = None,
    ) -> None:
        super().__init__(mask, None)
        if interval is not None and interval < 8:
            raise ValueError(
                "Feedback windows must allow at least eight tokens"
            )
        self.interval = interval
        self.targets = (
            (target,) * len(mask) if isinstance(target, str) else target
        )
        if (
            len(self.targets) != len(mask)
            or len(choices) != len(mask)
            or not all(self.targets)
        ):
            raise ValueError("Missing target language or steering choice")
        if effects is None:
            if (
                policy is None
                or not policy.continuity
                or any(c.estimates for c in choices)
            ):
                raise ValueError(
                    "Uncalibrated effects require a continuity check"
                )
        elif any(
            c.option not in effects.options
            or len(c.estimates) != len(effects.options)
            for c in choices
        ):
            raise ValueError("Missing or incompatible steering predictions")
        self.effects = effects
        self.choices = choices
        self.guard = guard
        self.policy = policy
        self.pulse_width = policy.pulse if policy is not None else 0
        self.options = [c.option for c in choices]
        self.reset()

    def reset(self) -> None:
        self.deferred = False
        self.attempts: list[list[Attempt]] = [[] for _ in self.choices]
        self.semantic_count = torch.zeros_like(self.step)
        self.next_semantic = torch.zeros_like(self.step)
        self.lexical_seen = torch.zeros_like(self.applied)
        self.semantic: Tensor | None = None
        self.predictions: dict[
            int, tuple[tuple[float, ...] | None, bool, bool]
        ] = {}
        self.guard.memory.reset()

    def begin(self, states: Tensor) -> None:
        super().begin(states)
        self.reset()

    def scan(self, history: Recurrence) -> Tensor | None:
        lag = self.guard.memory.scan(history)
        self.deferred = self.budget(history.step, 32) < 8
        self.semantic = None
        if lag is None or history.step < 64:
            return None
        limit = self.policy.attempts if self.policy is not None else 1
        eligible = (
            history.active
            & history.lag.eq(0)
            & self.step.eq(0)
            & (self.semantic_count < limit)
            & (self.next_semantic <= history.step)
            & lag.gt(0)
        )
        self.semantic_count.add_(eligible)
        if self.policy is not None:
            self.next_semantic.masked_fill_(
                eligible, history.step + self.policy.spacing
            )
        self.semantic = torch.where(eligible, lag, 0)
        return self.semantic

    def candidates(self, ready: Tensor) -> Tensor:
        if self.deferred:
            return torch.zeros_like(ready)
        first = super().candidates(ready)
        if self.policy is None:
            return first
        available = ~self.lexical_seen
        if self.semantic is not None:
            available |= self.semantic.gt(0)
        return first & available

    def periods(self, history: Recurrence) -> Tensor:
        if self.semantic is None:
            return history.lag
        return torch.where(self.semantic.gt(0), self.semantic, history.lag)

    def budget(self, step: int, remaining: int) -> int:
        if self.interval is None:
            return remaining
        return min(remaining, self.interval - step % self.interval)

    def windows(
        self, history: Recurrence, first: Tensor, remaining: int
    ) -> list[int]:
        remaining = self.budget(history.step, remaining)
        recent = torch.stack(history.matches[-64:]).count_nonzero(0)
        return [
            Window.width(p, n, remaining, semantic=not lag)
            for p, n, lag in zip(
                self.periods(history)[first].tolist(),
                recent[first].tolist(),
                history.lag[first].tolist(),
                strict=True,
            )
        ]

    def choose(self, first: Tensor, values: Tensor) -> Tensor:
        rows = first.nonzero().flatten().tolist()
        if self.effects is None:
            for i in rows:
                self.predictions[i] = (None, False, True)
            return first.new_ones(len(rows))
        estimate = self.effects.estimate(
            values, [self.options[i] for i in rows]
        )
        semantic = (
            self.semantic[first].gt(0).tolist()
            if self.semantic is not None
            else [False] * len(rows)
        )
        allowed = estimate.allow().tolist()
        for j, (i, detail, supported) in enumerate(
            zip(
                rows,
                estimate.effects.tolist(),
                estimate.supported.tolist(),
                strict=True,
            )
        ):
            if semantic[j]:
                score = self.choices[i].estimates[
                    self.effects.options.index(self.options[i])
                ]
                allowed[j] = (
                    score.compliance >= 0.6
                    and score.meaning >= 0.6
                    and (
                        score.relevance >= 0.35
                        if self.policy is not None
                        else min(score.fluency, score.relevance) >= 0.25
                    )
                )
                self.predictions[i] = (None, False, allowed[j])
            else:
                self.predictions[i] = (
                    tuple(detail) if supported else None,
                    supported,
                    allowed[j],
                )
        return first.new_tensor(allowed)

    def improves(
        self,
        history: Recurrence,
        first: Tensor,
        current: Tensor,
        proposal: Tensor,
    ) -> Tensor:
        super().improves(history, first, current, proposal)
        passed = []
        for i in first.nonzero().flatten().tolist():
            forecast = self.forecasts.get(i)
            semantic = bool(history.lag[i] == 0)
            review = None
            good = False
            if forecast is not None and not (
                self.policy is not None
                and self.policy.joint
                and forecast.control.tokens == forecast.treatment.tokens
            ):
                review = self.guard.compare(
                    i, history.step, history.tokens[i], forecast
                )
                if self.policy is not None and self.policy.continuity:
                    good = Continuity(
                        tuple(history.tokens[i].tolist())
                    ).allows(
                        review,
                        forecast,
                        self.targets[i],
                        semantic=semantic,
                        joint=self.policy.joint,
                    )
                elif semantic and self.policy is not None:
                    good = self.policy.allows(
                        review, forecast, self.targets[i]
                    )
                else:
                    good = review.allows(
                        forecast, self.targets[i], semantic=semantic
                    )
            effects, supported, approved = self.predictions[i]
            self.attempts[i].append(
                Attempt(
                    history.step,
                    semantic,
                    forecast,
                    review,
                    effects,
                    supported,
                    approved,
                    approved and good,
                )
            )
            passed.append(good)
        return first.new_tensor(passed)

    def record(
        self, first: Tensor, step: int, values: Tensor, accepted: Tensor
    ) -> None:
        super().record(first, step, values, accepted)
        if self.policy is not None:
            literal = (
                first if self.semantic is None else first & self.semantic.eq(0)
            )
            self.lexical_seen |= literal
            rejected = first & ~self.applied
        elif self.semantic is not None:
            rejected = first & self.semantic.gt(0) & ~self.applied
        else:
            return
        self.step[rejected] = 0
        self.features[rejected] = 0.0
        for i in rejected.nonzero().flatten().tolist():
            self.forecasts.pop(i, None)

    def receipts(self) -> list[dict[str, object]]:
        return [
            asdict(row)
            | {
                "choice": asdict(self.choices[i]),
                "options": [asdict(o) for o in self.effects.options]
                if self.effects
                else [],
                "target": self.targets[i],
                "attempts": [asdict(a) for a in self.attempts[i]],
                "echoes": [asdict(e) for e in self.guard.memory.events[i]],
            }
            for i, row in enumerate(self.records())
        ]
