from dataclasses import dataclass
from math import isfinite

from steering.directions import PairDirections
from steering.echo_control import EchoControl
from steering.echo_training import EchoBank


@dataclass(frozen=True)
class EchoPolicy:
    bank: EchoBank
    layer: int = 18
    strength: float = 0.8

    def __post_init__(self) -> None:
        if (
            not 0 <= self.layer < self.bank.vectors.size(0)
            or not isfinite(self.strength)
            or self.strength <= 0
        ):
            raise ValueError("Invalid echo policy")

    def control(
        self, directions: PairDirections, limit: int
    ) -> EchoControl | None:
        if limit <= EchoControl.opening:
            return None
        strengths = [
            self.strength if t == self.bank.target else 0.0
            for _, t in directions.pairs
        ]
        if not any(strengths):
            return None
        return EchoControl.build(
            self.layer,
            self.bank.vectors[self.layer],
            directions.difference(self.layer),
            strengths,
        )
