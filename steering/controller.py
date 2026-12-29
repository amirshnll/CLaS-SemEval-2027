from dataclasses import dataclass
from math import log1p

import torch
from torch import Tensor

from steering.features import Protection
from steering.policy import Action, Alternatives, Policy


@dataclass(frozen=True)
class Actuator:
    options: Alternatives
    protection: Protection

    def features(self, states: Tensor, position: int) -> Tensor:
        margin = self.options.probe.margin(states)
        alignment = (states @ self.options.vectors[1:].T) / states.norm(
            dim=-1, keepdim=True
        ).clamp_min(1e-6)
        protected = (states @ self.protection.basis.T).norm(dim=-1)
        time = torch.full_like(margin, log1p(position))
        return torch.cat(
            (torch.stack((margin, protected, time), 1), alignment), 1
        )

    def changes(self, states: Tensor) -> Tensor:
        updates = self.options.updates(states)
        confidence = self.options.probe.margin(states).sigmoid()
        scale = 1.0 - 0.85 * confidence[:, None, None]
        scaled = torch.cat((updates[:, :-1] * scale, updates[:, -1:]), 1)
        return self.protection.apply(scaled)


class Controller:
    def __init__(
        self,
        actuator: Actuator,
        policy: Policy | None,
        forced: Action | None = None,
        skip: int = 0,
    ) -> None:
        if policy is None and forced is None:
            raise ValueError("Provide a fitted policy or an explicit action")
        self.actuator = actuator
        self.policy = policy
        self.forced = forced
        self.position = 0
        self.skip = skip
        self.primed = 0
        self.usage = torch.zeros(
            len(Action),
            device=actuator.options.vectors.device,
            dtype=torch.long,
        )

    def __call__(self, states: Tensor) -> Tensor:
        if self.position < self.skip:
            self.primed += len(states)
            self.position += 1
            return torch.zeros_like(states)
        if self.forced is not None:
            choices = torch.full(
                (len(states),), int(self.forced), device=states.device
            )
        elif self.policy is not None:
            choices = self.policy.choose(
                self.actuator.features(states, self.position)
            )
        else:
            raise RuntimeError("Missing intervention policy")
        self.position += 1
        self.usage.scatter_add_(0, choices, torch.ones_like(choices))
        changes = self.actuator.changes(states)
        return changes[
            torch.arange(len(states), device=states.device), choices
        ]

    def counts(self) -> dict[str, int]:
        return {
            action.name.lower(): n
            for action, n in zip(Action, self.usage.tolist(), strict=True)
        }
