from collections.abc import Mapping, Sequence

from steering.anticipation import LeadAudit, LeadReport
from steering.cues import TokenCues
from steering.language_fit import WindowLabels


class Onsets:
    def __init__(
        self, labels: WindowLabels, source: str, cues: TokenCues
    ) -> None:
        self.labels = labels
        self.source = source
        self.shared = cues.shared
        self.history: list[float] = cues.history.tolist()

    def candidates(self, values: list[float]) -> list[int]:
        candidates: list[int] = []
        for j in range(8, len(values)):
            if not self.shared:
                start = max(0, j - 12)
                if values[j] < 0 and min(values[start:j]) >= 0:
                    candidates.append(j)
                continue
            start = j - 3
            end = j + 16
            if (
                values[j] < -0.5
                and min(values[start:j]) >= -0.5
                and sum(z < -0.35 for z in values[j:end]) >= 3
            ):
                candidates.append(j)
        return candidates

    def measure(
        self, tokens: list[int], warnings: Sequence[int], stops: Sequence[int]
    ) -> LeadReport:
        length = next(
            (k for k, x in enumerate(tokens) if x in stops), len(tokens)
        )
        ids = tokens[:length]
        evidence = [
            self.history[x] if 0 <= x < len(self.history) else 0.0 for x in ids
        ]
        onsets = []
        decode = self.labels.tokenizer.decode
        for j in self.candidates(evidence):
            start = max(0, j - 32)
            end = j + 40
            prefix = decode(ids[start:j])
            future = decode(ids[j:end])
            if (
                self.labels.label(prefix) == 0
                and self.labels.label(future) == 1
                and self.labels.detector.identify(future) == self.source
            ):
                onsets.append(j + 1)
        return LeadAudit().score(
            [k for k in warnings if k < length], onsets, length
        )

    def exact(
        self,
        tokens: list[int],
        trace: Sequence[Mapping[str, float]],
        stops: Sequence[int],
    ) -> LeadReport:
        length = next(
            (k for k, x in enumerate(tokens) if x in stops), len(tokens)
        )
        starts = self.measure(tokens, [], stops).onsets
        missed = set(starts)
        warnings: list[int] = []
        leads: list[int] = []
        false_alarms: list[int] = []
        for frame in trace:
            step = frame.get("step", -1.0)
            lead = frame.get("lead", -1.0)
            if (
                frame.get("gain") != 0.0
                or not 8 <= step < length
                or not 2 <= lead <= 13
                or int(step) != step
                or int(lead) != lead
                or (warnings and step <= warnings[-1])
            ):
                raise ValueError(
                    "Expected ordered multi-token "
                    "warnings from an unmodified response"
                )
            warnings.append(int(step))
            predicted = int(step + lead)
            if predicted in missed:
                leads.append(int(lead))
                missed.remove(predicted)
            else:
                false_alarms.append(int(step))
        return LeadReport(
            starts,
            tuple(warnings),
            tuple(leads),
            tuple(sorted(missed)),
            tuple(false_alarms),
        )
