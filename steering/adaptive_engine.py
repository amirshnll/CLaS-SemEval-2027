from dataclasses import dataclass

import torch

from steering.decoder import Runtime, Tokens
from steering.future_guard import FutureGuard
from steering.guided_probe import GuidedProbe
from steering.joint_effect import Adaptation, JointEffect
from steering.joint_policy import JointPolicy
from steering.language import Detector
from steering.meaning import Encoder
from steering.refinement import Refinement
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
    refinement: Refinement | None = None

    @classmethod
    def load(
        cls,
        runtime: Runtime,
        target: str,
        calibration: Adaptation,
        reference: ResponseEffect,
        refinement: Refinement | None = None,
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
            refinement,
        )

    @torch.inference_mode()
    def probe(self, questions: list[str], batch: Tokens) -> GuidedProbe:
        if batch.content is None or len(batch.ids) != len(questions):
            raise ValueError("Expected one token mask per question")
        vectors = self.encoder.encode(questions)
        tuning = self.refinement
        decisions = self.policy.choose(
            vectors, fluency=tuning.fluency if tuning else None
        )
        memory = SemanticMemory(
            self.runtime,
            self.encoder,
            len(questions),
            corroborate=tuning is not None,
        )
        guard = FutureGuard(
            memory,
            self.detector,
            questions,
            vectors,
            full_window=tuning is not None,
        )
        return GuidedProbe(
            batch.content,
            self.effects,
            decisions,
            guard,
            self.target,
            policy=tuning.semantic if tuning else None,
        )
