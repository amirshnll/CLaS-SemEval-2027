from dataclasses import dataclass

import torch
from torch import Tensor

from steering.anticipation import Preview
from steering.cues import TokenCues
from steering.decoder import Decoder
from steering.departure import ExitModel, Windows
from steering.horizon import Horizon
from steering.lookahead import Lookahead
from steering.recurrence import Recurrence
from steering.rollout import Rollout


@dataclass(frozen=True)
class ExitPolicy:
    floor: float = 1.0
    low: float = 0.05
    high: float = 0.45
    early: bool = False
    preview: float | None = None
    filtered: bool = False
    horizon: int = 1

    def __post_init__(self) -> None:
        if (
            not 0 <= self.floor <= 1
            or not 0 < self.low < self.high <= 1
            or not isinstance(self.early, bool)
            or not isinstance(self.filtered, bool)
            or type(self.horizon) is not int
            or self.horizon != 1
            and (not self.filtered or not 6 <= self.horizon <= 16)
            or self.filtered
            and self.preview is None
            or self.preview is not None
            and (
                type(self.preview) not in {float, int}
                or not 0 <= self.preview <= 10
                or self.floor != 1
            )
        ):
            raise ValueError("Invalid exit policy")

    def supports(self, method: str) -> bool:
        return method in {"stream", "fixed"} or (
            method == "base" and self.horizon > 1
        )


class ExitController:
    def __init__(
        self,
        model: ExitModel,
        policy: ExitPolicy,
        cues: TokenCues | None = None,
    ) -> None:
        if (
            policy.filtered != (cues is not None)
            or cues is not None
            and (
                len(cues.history) != len(model.table)
                or cues.history.device != model.table.device
            )
        ):
            raise ValueError(
                "Expected matching language cues for the filtered preview"
            )
        self.model = model
        self.policy = policy
        evidence = cues.history if cues is not None else model.table[:, 0]
        self.ahead: Lookahead | Horizon | None = (
            Lookahead(Preview(evidence, policy.high, cues), policy.preview)
            if policy.preview is not None
            else None
        )
        self.samples: list[Tensor] = []
        self.level: Tensor | None = None
        self.batch = 0

    def prepare(self, decoder: Decoder, mask: Tensor) -> None:
        if self.policy.horizon > 1 and self.ahead is not None:
            self.ahead = Horizon(
                self.ahead.preview,
                self.ahead.gain,
                Rollout(decoder),
                mask,
                self.policy.horizon,
            )

    def adjust(
        self, history: Recurrence, baseline: Tensor, release: Tensor
    ) -> Tensor:
        if self.ahead is not None:
            return baseline
        step = history.step
        if not step:
            self.samples.clear()
            self.batch = len(history.tokens)
            self.level = None
        observe = step > 0 and step % Windows.stride == 0
        if observe:
            risk = self.model.risk(history.tokens)
            stride = Windows.stride
            ids = history.tokens[:, -stride:]
            known = self.model.table[ids].ne(0).any(2).any(1)
            p = self.policy
            boost = ((risk - p.low) / (p.high - p.low)).clamp(0, 1)
            cut = (risk < p.low) & (step >= 24)
            self.level = torch.where(
                known, torch.where(cut, p.floor - 1, boost), 0.0
            )
        if self.level is None:
            return baseline * history.active
        recent = (history.last > 0) & (step - history.last < Windows.stride)
        level = torch.where(recent, self.level.clamp_max(0), self.level)
        scale = torch.where(
            level > 0,
            baseline + level * (release - baseline),
            baseline * (1 + level),
        )
        scale = scale * history.active
        if observe:
            self.samples.append(
                torch.stack([risk, baseline, scale, recent, history.active], 1)
            )
        return scale

    def readings(self) -> list[list[dict[str, float]]]:
        if self.ahead is not None:
            return self.ahead.readings()
        if not self.samples:
            return [[] for _ in range(self.batch)]
        return [
            [
                {
                    "step": i * Windows.stride,
                    "risk": risk,
                    "baseline": base,
                    "scale": scale,
                    "loop": bool(loop),
                }
                for i, (risk, base, scale, loop, active) in enumerate(row, 1)
                if active
            ]
            for row in torch.stack(self.samples, 1).tolist()
        ]
