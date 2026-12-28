from collections.abc import Sequence

from steering.anticipation import LeadAudit, LeadReport
from steering.cues import TokenCues
from steering.language_fit import WindowLabels


class Onsets:
    def __init__(self, labels: WindowLabels, source: str, cues: TokenCues) -> None:
        self.labels = labels
        self.source = source
        self.shared = cues.shared
        self.history: list[float] = cues.history.tolist()

    def candidates(self, values: list[float]) -> list[int]:
        if not self.shared:
            return [
                j
                for j in range(8, len(values))
                if values[j] < 0 and min(values[max(0, j - 12) : j]) >= 0
            ]
        return [
            j
            for j in range(8, len(values))
            if values[j] < -0.5
            and min(values[j - 3 : j]) >= -0.5
            and sum(z < -0.35 for z in values[j : j + 16]) >= 3
        ]

    def measure(
        self, tokens: list[int], warnings: Sequence[int], stops: Sequence[int]
    ) -> LeadReport:
        length = next((k for k, x in enumerate(tokens) if x in stops), len(tokens))
        ids = tokens[:length]
        evidence = [self.history[x] if 0 <= x < len(self.history) else 0.0 for x in ids]
        onsets = []
        decode = self.labels.tokenizer.decode
        for j in self.candidates(evidence):
            prefix = decode(ids[max(0, j - 32) : j])
            future = decode(ids[j : j + 40])
            if (
                self.labels.label(prefix) == 0
                and self.labels.label(future) == 1
                and self.labels.detector.identify(future) == self.source
            ):
                onsets.append(j + 1)
        return LeadAudit().score([k for k in warnings if k < length], onsets, length)
