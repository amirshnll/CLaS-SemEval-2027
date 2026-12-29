from dataclasses import dataclass

import torch
from torch import Tensor

from steering.baselines import DiffMean
from steering.decoder import Runtime
from steering.moments import Profiles
from steering.pulses import Frame, Intervention, LanguageSpace, Schedule


@dataclass(frozen=True)
class ComparisonSet:
    states: Tensor
    effects: Tensor
    questions: Tensor | None = None

    @property
    def groups(self) -> Tensor:
        if self.questions is None:
            return torch.arange(len(self.states), device=self.states.device)
        if (
            self.questions.shape != (len(self.states),)
            or self.questions.dtype != torch.long
            or (self.questions < 0).any()
        ):
            raise ValueError("Invalid question identifiers")
        return self.questions.to(self.states.device)

    @classmethod
    def matched(
        cls, features: Tensor, outcomes: Tensor, active: list[int]
    ) -> "ComparisonSet":
        if (
            features.ndim != 2
            or len(features) % 3
            or outcomes.shape != (len(features), 3)
            or len(active) != len(set(active))
            or any(not 0 <= i < len(features) // 3 for i in active)
        ):
            raise ValueError("Invalid matched observations")
        groups = features.reshape(-1, 3, features.size(1))[active]
        if not torch.allclose(
            groups, groups[:, :1].expand_as(groups), atol=1e-5, rtol=1e-4
        ):
            raise ValueError("States diverged before treatment")
        scores = outcomes.reshape(-1, 3, 3)[active]
        return cls(
            groups[:, 0],
            scores[:, 1:] - scores[:, :1],
            torch.tensor(active, dtype=torch.long, device=features.device),
        )


@dataclass(frozen=True)
class Continuations:
    tokens: Tensor
    frames: dict[int, Frame]
    stops: set[int]

    def lengths(self) -> list[int]:
        return Branches.lengths(self.tokens, self.stops)

    def survivors(self, step: int, width: int) -> list[int]:
        return Branches.active(self.tokens, step, width, self.stops)

    def readings(self) -> list[list[dict[str, object]]]:
        return Branches.trace(self.tokens, self.frames, self.stops)


@dataclass(frozen=True)
class Branches:
    runtime: Runtime
    profiles: Profiles
    source: str
    target: str
    reference: DiffMean

    @staticmethod
    def lengths(tokens: Tensor, stops: set[int]) -> list[int]:
        return [
            next((i for i, t in enumerate(row) if t in stops), len(row))
            for row in tokens.tolist()
        ]

    @classmethod
    def active(
        cls, tokens: Tensor, step: int, width: int, stops: set[int]
    ) -> list[int]:
        if step < 0 or width < 1 or tokens.ndim != 2 or len(tokens) % width:
            raise ValueError("Incomplete continuation groups")
        lengths = cls.lengths(tokens, stops)
        active = []
        for i in range(0, len(tokens), width):
            stop = i + width
            prefix = tokens[i:stop, :step]
            if not torch.equal(prefix, prefix[:1].expand_as(prefix)):
                raise ValueError("Generated prefixes do not match")
            if step < tokens.size(1) and min(lengths[i:stop]) >= step:
                active.append(i // width)
        return active

    @classmethod
    def trace(
        cls, tokens: Tensor, frames: dict[int, Frame], stops: set[int]
    ) -> list[list[dict[str, object]]]:
        lengths = cls.lengths(tokens, stops)
        records: list[list[dict[str, object]]] = [[] for _ in lengths]
        for step, frame in sorted(frames.items()):
            if frame.downstream is None:
                raise ValueError("Incomplete downstream observation")
            for i, (before, after, later, scale) in enumerate(
                zip(
                    frame.features.tolist(),
                    frame.after.tolist(),
                    frame.downstream.tolist(),
                    frame.scale.tolist(),
                    strict=True,
                )
            ):
                if step <= lengths[i]:
                    records[i].append(
                        {
                            "step": step,
                            "features": before,
                            "after": after,
                            "downstream": later,
                            "scale": scale,
                        }
                    )
        return records

    def space(self, layer: int) -> LanguageSpace:
        return LanguageSpace(
            self.profiles.residual[:, layer],
            self.profiles.index(self.source),
            self.profiles.index(self.target),
        )

    @torch.inference_mode()
    def generate(
        self, prompts: list[str], schedule: Schedule, limit: int
    ) -> Continuations:
        decoder = self.runtime.decoder
        config = decoder.model.generation_config
        eos = config.eos_token_id if config is not None else None
        stops = (
            set(eos if isinstance(eos, list) else [eos])
            if eos is not None
            else set()
        )
        layer = self.reference.layer
        later = min(layer + 3, decoder.depth - 1)
        if later <= layer:
            raise ValueError("Reserve a downstream layer for readout")
        strength = torch.full(
            (len(prompts),),
            self.reference.strength,
            device=self.runtime.device,
        )
        intervention = Intervention(
            self.space(layer), self.space(later), strength, schedule
        )
        batch = self.runtime.encode(prompts)
        with intervention.attach(
            decoder.layer(layer).block, decoder.layer(later).block
        ):
            tokens = decoder.generate(batch, limit)
        return Continuations(tokens, intervention.frames, stops)
