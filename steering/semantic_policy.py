from dataclasses import dataclass

from steering.counterfactual import Forecast
from steering.future_guard import Comparison


@dataclass(frozen=True)
class SemanticPolicy:
    attempts: int = 3
    spacing: int = 48
    pulse: int = 4
    continuity: bool = False
    joint: bool = False

    def __post_init__(self) -> None:
        if (
            type(self.continuity) is not bool
            or type(self.joint) is not bool
            or (self.joint and not self.continuity)
            or type(self.attempts) is not int
            or not 1 <= self.attempts <= 5
            or type(self.spacing) is not int
            or not 32 <= self.spacing <= 256
            or type(self.pulse) is not int
            or not 1 <= self.pulse <= 8
        ):
            raise ValueError("Invalid semantic retry or pulse settings")

    @staticmethod
    def repeats(tokens: tuple[int, ...]) -> int:
        return max(0, len(tokens) - 2) - len(
            set(zip(tokens, tokens[1:], tokens[2:]))
        )

    def allows(
        self, review: Comparison, forecast: Forecast, target: str
    ) -> bool:
        a, b = forecast.control, forecast.treatment
        if (
            not review.protected(forecast, target)
            or b.matches > a.matches
            or a.tokens == b.tokens
        ):
            return False
        length = min(len(a.tokens), len(b.tokens))
        if length < 8:
            return False
        fewer = self.repeats(a.tokens[:length]) - self.repeats(
            b.tokens[:length]
        )
        if fewer < 0:
            return False
        gain = review.control.echo - review.treatment.echo
        corroborated = a.matches - b.matches >= 2 or fewer >= 2
        return gain > 0.01 or (gain >= 0.003 and corroborated)
