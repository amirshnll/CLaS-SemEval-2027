from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from steering.cues import TokenCues


@dataclass(frozen=True)
class Preview:
    evidence: Tensor
    threshold: float
    cues: TokenCues | None = None

    def __post_init__(self) -> None:
        if (
            self.evidence.ndim != 1
            or not self.evidence.numel()
            or not (self.evidence.abs() <= 1).all()
            or not 0 < self.threshold <= 1
        ):
            raise ValueError("Invalid language preview")

    def lookup(self, ids: Tensor) -> Tensor:
        size = len(self.evidence)
        return torch.where(
            (ids >= 0) & (ids < size),
            self.evidence[ids.clamp(0, size - 1)],
            0.0,
        )

    def established(self, ids: Tensor) -> Tensor:
        values = self.lookup(ids)
        established = (values > 0.35).sum(1) >= 2
        clean = (values[:, -3:] >= -0.5).all(1)
        return established & clean & (values.sum(1) > 0.75)

    def risk(self, prefix: Tensor, scores: Tensor) -> Tensor:
        if (
            prefix.ndim != 2
            or prefix.size(1) < 8
            or prefix.dtype != torch.long
            or scores.ndim != 2
            or len(scores) != len(prefix)
            or scores.size(1) < len(self.evidence)
        ):
            raise ValueError(
                "Expected aligned histories and vocabulary scores"
            )
        ids = prefix[:, -16:]
        target = self.established(ids)
        top, indices = scores.topk(min(16, scores.size(1)), dim=1)
        if self.cues is not None:
            return torch.where(
                target, self.cues.support(ids, indices, top), 0.0
            )
        mass = top.float().softmax(1)
        expected = (mass * self.lookup(indices)).sum(1)
        return torch.where(target, (-expected).clamp(0, 1), 0.0)

    def alert(self, risk: Tensor, active: Tensor) -> Tensor:
        return active & (risk >= self.threshold)


@dataclass(frozen=True)
class LeadReport:
    onsets: tuple[int, ...]
    warnings: tuple[int, ...]
    leads: tuple[int, ...]
    missed: tuple[int, ...]
    false_alarms: tuple[int, ...]


@dataclass(frozen=True)
class LeadAudit:
    horizon: int = 8

    def __post_init__(self) -> None:
        if self.horizon < 1:
            raise ValueError("Expected a positive prediction horizon")

    def episodes(
        self, positions: Sequence[int], length: int
    ) -> tuple[int, ...]:
        events = []
        previous = -1
        for position in positions:
            if not previous < position <= length:
                raise ValueError("Expected ordered unique token positions")
            if previous < 0 or position - previous > self.horizon:
                events.append(position)
            previous = position
        return tuple(events)

    def score(
        self, warnings: Sequence[int], onsets: Sequence[int], length: int
    ) -> LeadReport:
        if (
            length < 0
            or (onsets and onsets[0] < 1)
            or (warnings and warnings[-1] >= length)
        ):
            raise ValueError("Expected warnings before token generation")
        alerts = self.episodes(warnings, length)
        starts = self.episodes(onsets, length)
        remaining = set(alerts)
        leads = []
        missed = []
        for start in starts:
            eligible = [p for p in remaining if 1 <= start - p <= self.horizon]
            if not eligible:
                missed.append(start)
                continue
            first = min(eligible)
            remaining.remove(first)
            leads.append(start - first)
        return LeadReport(
            starts,
            alerts,
            tuple(leads),
            tuple(missed),
            tuple(sorted(remaining)),
        )
