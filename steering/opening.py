from dataclasses import dataclass
from typing import ClassVar

from torch import Tensor
from torch.nn.functional import cosine_similarity

from steering.adaptive import Option
from steering.language import Detector
from steering.meaning import Fidelity
from steering.portfolio import Prompt
from steering.token_control import Envelope


@dataclass(frozen=True)
class Opening:
    language: str
    similarity: float
    repetition: float
    missing_numbers: float

    def __post_init__(self) -> None:
        if not -1 <= self.similarity <= 1 or not all(
            0 <= value <= 1
            for value in (self.repetition, self.missing_numbers)
        ):
            raise ValueError("Invalid opening evidence")

    @classmethod
    def measure(
        cls,
        prompts: list[Prompt],
        texts: list[str],
        questions: Tensor,
        answers: Tensor,
        detector: Detector,
    ) -> list["Opening"]:
        if (
            questions.ndim != 2
            or questions.shape != answers.shape
            or len(prompts) != len(answers)
        ):
            raise ValueError("Expected paired question and opening vectors")
        similarity = cosine_similarity(
            questions.float(), answers.float(), dim=1
        ).clamp(-1, 1)
        return [
            cls(
                detector.identify(text)
                if sum(c.isalpha() for c in text) >= 10
                else "unk",
                score,
                Fidelity.repetition(text),
                Fidelity.number_loss(prompt.text, text),
            )
            for prompt, text, score in zip(
                prompts, texts, similarity.tolist(), strict=True
            )
        ]


@dataclass(frozen=True)
class BoundaryPolicy:
    target: str
    width: ClassVar[int] = 128
    envelope: ClassVar[Envelope] = Envelope(
        opening=0.8, sustain=0.2, context=0.0
    )

    @property
    def option(self) -> Option:
        return Option("stream", 16, 6.5 if self.target == "sw" else 5.25)

    def review(self, base: Opening) -> bool:
        return base.language != self.target or base.repetition >= 0.1

    def prefer(self, base: Opening, candidate: Opening) -> bool:
        if not self.review(base) or candidate.language != self.target:
            return False
        if candidate.repetition > 0.15 or candidate.similarity < 0.65:
            return False
        if base.language != self.target:
            return candidate.similarity >= base.similarity - 0.1
        return (
            candidate.similarity >= base.similarity - 0.04
            and candidate.missing_numbers <= base.missing_numbers
            and candidate.repetition <= base.repetition - 0.05
        )
