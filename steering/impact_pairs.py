from dataclasses import dataclass

import torch
from torch import Tensor

from steering.adaptive import Correction, Option
from steering.decoder import Tokens
from steering.impact import ImpactProbe, Intervention
from steering.recovery import Recovery
from steering.response_effect import Observation


class PairedProbe(ImpactProbe):
    def __init__(self, mask: Tensor) -> None:
        super().__init__(mask)
        if len(mask) % 2 or not torch.equal(mask[::2], mask[1::2]):
            raise ValueError(
                "Expected identical question masks in adjacent rows"
            )

    def choose(self, first: Tensor, values: Tensor) -> Tensor:
        if not torch.equal(first[::2], first[1::2]) or not torch.allclose(
            values[::2], values[1::2], atol=1e-5
        ):
            raise ValueError(
                "Intervention and control must share a decision state"
            )
        return (
            torch.arange(len(values), device=values.device).remainder(2).bool()
        )


@dataclass(frozen=True)
class Pair:
    question: str
    point: Intervention
    control: str
    treatment: str


@dataclass(frozen=True)
class PairedBatch:
    correction: Correction
    option: Option
    recovery: Recovery

    def __post_init__(self) -> None:
        if not self.recovery.escape or not self.recovery.min_matches:
            raise ValueError("Expected an active repetition intervention")

    @staticmethod
    def duplicate(batch: Tokens) -> Tokens:
        if batch.content is None:
            raise ValueError("Missing question mask")
        return Tokens(
            batch.ids.repeat_interleave(2, 0),
            batch.mask.repeat_interleave(2, 0),
            batch.content.repeat_interleave(2, 0),
        )

    @staticmethod
    def verify(tokens: Tensor, steps: list[int]) -> None:
        if (
            tokens.ndim != 2
            or len(tokens) != 2 * len(steps)
            or any(t < 0 or t >= tokens.size(1) for t in steps)
        ):
            raise ValueError("Inconsistent sequence lengths or decision times")
        limits = tokens.new_tensor([t or tokens.size(1) for t in steps])
        prefix = (
            torch.arange(tokens.size(1), device=tokens.device)
            < limits[:, None]
        )
        if (prefix & tokens[::2].ne(tokens[1::2])).any():
            raise ValueError("The pair diverged before intervention")

    @torch.inference_mode()
    def generate(self, questions: list[str]) -> list[Pair]:
        if not questions or len(
            {Observation.fingerprint(q) for q in questions}
        ) != len(questions):
            raise ValueError("Expected distinct paired questions")
        runtime = self.correction.runtime
        batch = self.duplicate(runtime.encode(questions))
        assert batch.content is not None
        probe = PairedProbe(batch.content)
        result = self.recovery.generate(
            self.correction, batch, self.option, 1024, probe=probe
        )
        records = probe.records()[::2]
        self.verify(result.tokens, [r.step for r in records])
        answers = runtime.decode(result.tokens)
        return [
            Pair(q, row, x, y)
            for q, row, x, y in zip(
                questions, records, answers[::2], answers[1::2], strict=True
            )
        ]
