from collections.abc import Iterable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from typing import cast

import torch
from torch import Tensor

from steering.controller import Actuator, Controller
from steering.decoder import Decoder, Tokens
from steering.discovery import DiscoveryResult
from steering.hooks import Edit, Recorder
from steering.outcomes import Outcomes, Vocabulary
from steering.policy import Action, Policy
from steering.prefix import Prefix


@dataclass(frozen=True)
class Plan:
    index: int
    actuator: Actuator
    policy: Policy
    prefix: Prefix | None = None

    @contextmanager
    def intervene(
        self,
        decoder: Decoder,
        action: Action | None = None,
        batch: Tokens | None = None,
    ) -> Iterator[Controller]:
        with ExitStack() as stack:
            skip = 0
            if action is None and self.prefix is not None:
                stack.enter_context(
                    self.prefix.apply(
                        decoder.layer(self.prefix.layer).block, batch
                    )
                )
                skip = self.prefix.steps
            control = Controller(self.actuator, self.policy, action, skip)
            stack.enter_context(
                Edit(decoder.layer(self.index).block, control).apply()
            )
            yield control


@dataclass(frozen=True)
class Calibration:
    plan: Plan
    rows: int
    mean_gains: dict[str, float]


@dataclass(frozen=True)
class Example:
    features: Tensor
    drift: Tensor
    gains: Tensor


class Calibrator:
    def __init__(
        self, decoder: Decoder, vocabulary: Vocabulary, result: DiscoveryResult
    ) -> None:
        self.decoder = decoder
        self.outcomes = Outcomes(vocabulary, decoder.pad)
        self.index = result.index
        self.actuator = Actuator(result.alternatives, result.protection)

    @staticmethod
    def branches(batch: Tokens) -> Tokens:
        return Tokens(
            batch.ids.repeat_interleave(len(Action), 0),
            batch.mask.repeat_interleave(len(Action), 0),
        )

    def _meanings(self, tokens: Tensor) -> Tensor:
        embedding = self.decoder.model.get_input_embeddings()
        vectors = cast(Tensor, embedding(tokens)).float()
        mask = tokens.ne(self.decoder.pad).unsqueeze(-1)
        return (vectors * mask).sum(-2) / mask.sum(-2).clamp_min(1)

    def _compare(
        self, batch: Tokens, position: int, horizon: int
    ) -> tuple[Example, Tensor]:
        layer = self.decoder.layer(self.index)
        trace = Recorder(layer)
        with trace.record():
            self.decoder.logits(batch)
        states = trace.sample.residual
        features = self.actuator.features(states, position)
        changes = self.actuator.changes(states)
        with Edit(
            layer.block, lambda _: changes.flatten(0, 1), once=True
        ).apply():
            generated = self.decoder.generate(self.branches(batch), horizon)
        tokens = generated.reshape(len(states), len(Action), -1)
        cost = changes.norm(dim=-1) / max(self.actuator.options.limit, 1e-6)
        gains = self.outcomes.compare(tokens, self._meanings(tokens), cost)
        if tokens.size(2) < 2:
            drift = torch.zeros(len(states), device=states.device)
        else:
            drift = self.outcomes.vocabulary.drift(
                tokens[:, Action.NONE]
            ).float()
        return Example(features, drift, gains), tokens

    @torch.inference_mode()
    def fit(
        self,
        batches: Iterable[Tokens],
        horizon: int = 16,
        initial: Prefix | None = None,
    ) -> Calibration:
        if horizon < 2:
            raise ValueError("A drift horizon requires at least two tokens")
        rows: list[Example] = []
        config = self.decoder.model.generation_config
        stop = config.eos_token_id if config else None
        endings = [stop] if isinstance(stop, int) else list(stop or [])
        for batch in batches:
            start, tokens = self._compare(batch, 0, horizon)
            rows.append(start)
            if initial is not None:
                with initial.apply(
                    self.decoder.layer(initial.layer).block, batch
                ):
                    seed = self.decoder.generate(batch, initial.steps)
                valid = ~torch.isin(
                    seed, seed.new_tensor([self.decoder.pad, *endings])
                ).any(-1)
                if valid.any():
                    seeded = Tokens(
                        batch.ids[valid], batch.mask[valid]
                    ).append(seed[valid])
                    rows.append(
                        self._compare(seeded, seed.size(1), horizon)[0]
                    )
            for action, length in (
                (Action.NONE, horizon // 2),
                (Action.DIFFMEAN, horizon),
            ):
                prefix = tokens[:, action, :length]
                end_ids = prefix.new_tensor([self.decoder.pad, *endings])
                live = ~torch.isin(prefix, end_ids).any(-1)
                if live.any():
                    partial = Tokens(batch.ids[live], batch.mask[live]).append(
                        prefix[live]
                    )
                    example, _ = self._compare(
                        partial, prefix.size(1), horizon
                    )
                    rows.append(example)
        if not rows:
            raise ValueError("No calibration questions")
        features = torch.cat([r.features for r in rows])
        gains = torch.cat([r.gains for r in rows])
        drift = torch.cat([r.drift for r in rows])
        policy = Policy.fit(features, drift, gains)
        if (
            not torch.isfinite(policy.gain).all()
            or not torch.isfinite(policy.drift).all()
        ):
            raise ValueError("Non-finite calibration coefficients")
        averages = gains.mean(0).tolist()
        return Calibration(
            Plan(self.index, self.actuator, policy, initial),
            len(features),
            {a.name.lower(): averages[a] for a in Action},
        )
