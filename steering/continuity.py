from dataclasses import dataclass

from steering.answer_model import Expectation
from steering.counterfactual import Forecast
from steering.future_guard import Comparison, Reading


@dataclass(frozen=True)
class Continuity:
    prefix: tuple[int, ...]

    def hits(self, tokens: tuple[int, ...]) -> tuple[bool, ...]:
        past = tuple(t for t in self.prefix if t >= 0)
        seen = set(zip(past, past[1:], past[2:]))
        context = past[-2:]
        repeated = []
        for token in tokens:
            gram = (*context, token)
            repeated.append(gram in seen)
            if len(gram) == 3:
                seen.add((gram[0], gram[1], gram[2]))
            context = gram[-2:]
        return tuple(repeated)

    @staticmethod
    def quality(
        reading: Reading, hits: tuple[bool, ...], target: str
    ) -> float:
        repetition = sum(hits) / len(hits)
        return Expectation(
            max(0.0, min(1.0, reading.meaning)),
            1.0 - repetition,
            float(reading.language == target),
            repetition,
        ).quality

    def allows(
        self,
        review: Comparison,
        forecast: Forecast,
        target: str,
        *,
        semantic: bool,
        joint: bool = False,
    ) -> bool:
        control, treatment = forecast.control, forecast.treatment
        if (
            not review.protected(forecast, target)
            or control.tokens == treatment.tokens
            or treatment.matches > control.matches
        ):
            return False
        length = min(len(control.tokens), len(treatment.tokens))
        if length < 8:
            return False
        before = self.hits(control.tokens[:length])
        after = self.hits(treatment.tokens[:length])
        tail = length // 2
        reduction = sum(before) - sum(after)
        if reduction < 0 or sum(after[-tail:]) > sum(before[-tail:]):
            return False
        if joint and self.quality(
            review.treatment, after, target
        ) <= self.quality(review.control, before, target):
            return False
        improvement = review.control.echo - review.treatment.echo
        relief = control.matches - treatment.matches
        if semantic:
            if (
                improvement > 0.05
                and control.matches < 2
                and review.control.echo < 0.955
            ):
                return False
            return improvement >= 0.003 and (reduction >= 2 or relief >= 2)
        return (
            forecast.improves
            and improvement >= -0.005
            and (relief >= 2 or reduction >= 2)
        )
