from dataclasses import dataclass

import torch

from steering.decoder import Runtime, Tokens
from steering.future_guard import FutureGuard
from steering.guided_probe import GuidedProbe
from steering.joint_effect import Adaptation, JointEffect
from steering.joint_policy import JointPolicy
from steering.language import Detector
from steering.meaning import Encoder
from steering.response_effect import ResponseEffect
from steering.semantic_memory import SemanticMemory


@dataclass(frozen=True)
class AdaptiveEngine:
    runtime: Runtime
    target: str
    encoder: Encoder
    detector: Detector
    policy: JointPolicy
    effects: JointEffect

    @classmethod
    def load(
        cls,
        runtime: Runtime,
        target: str,
        calibration: Adaptation,
        reference: ResponseEffect,
    ) -> "AdaptiveEngine":
        if any(
            o.layer > max(0, runtime.decoder.depth - 3)
            for o in calibration.study.options
        ):
            raise ValueError("Steering must precede the recovery layer")
        return cls(
            runtime,
            target,
            Encoder.load(runtime.device),
            Detector.load(),
            calibration.study.fit(runtime.device),
            calibration.effects(reference),
        )

    @torch.inference_mode()
    def probe(self, questions: list[str], batch: Tokens) -> GuidedProbe:
        if batch.content is None or len(batch.ids) != len(questions):
            raise ValueError("Expected one token mask per question")
        vectors = self.encoder.encode(questions)
        decisions = self.policy.choose(vectors)
        memory = SemanticMemory(self.runtime, self.encoder, len(questions))
        guard = FutureGuard(memory, self.detector, questions, vectors)
        return GuidedProbe(batch.content, self.effects, decisions, guard, self.target)
