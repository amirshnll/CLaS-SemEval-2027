from collections.abc import Iterator
from dataclasses import asdict, dataclass

import torch
from torch import Tensor

from steering.answer_model import AnswerModel
from steering.channels import Atlas
from steering.competition import Corpus, Model
from steering.decoder import Runtime
from steering.directions import PairDirections
from steering.exit_control import ExitController
from steering.future_guard import FutureGuard
from steering.guided_probe import GuidedProbe
from steering.joint_policy import Choice
from steering.language import Detector
from steering.meaning import Encoder
from steering.moments import Profiles
from steering.neurons import NeuronSteering
from steering.portfolio import Portfolio, Prompt
from steering.recovery import Recovery
from steering.recurrence import Recurrence
from steering.regulation import Regulator
from steering.routing import Pair
from steering.semantic_memory import SemanticMemory
from steering.semantic_policy import SemanticPolicy
from steering.token_control import TokenControl


@dataclass(frozen=True)
class Schedule:
    corpus: Corpus
    pairs: list[Pair]

    def batches(self, size: int) -> Iterator[list[Prompt]]:
        if size < 1 or not self.pairs or len(set(self.pairs)) != len(self.pairs):
            raise ValueError(
                "Expected distinct language pairs and a positive batch size"
            )
        questions = {
            s: self.corpus.lines(s) for s in dict.fromkeys(s for s, _ in self.pairs)
        }
        batch = []
        for i in range(max(map(len, questions.values()))):
            for s, t in self.pairs:
                if i >= len(questions[s]):
                    continue
                batch.append(Prompt(s, t, questions[s][i]))
                if len(batch) == size:
                    yield batch
                    batch = []
        if batch:
            yield batch


@dataclass(frozen=True)
class EncodingWork:
    questions: int
    encoded: int
    reused: int
    inactive: int


@dataclass(frozen=True)
class Responses:
    answers: list[str]
    traces: list[dict[str, object]]
    tokens: Tensor
    work: EncodingWork | None = None


@dataclass(frozen=True)
class FluentRecovery(Recovery):
    sustain: float = 0.35
    stable: bool = True
    escape: float = 0.7
    min_matches: int = 16
    short_cycles: bool = True

    def scale(
        self, history: Recurrence, controller: ExitController | None = None
    ) -> Tensor:
        base = super().scale(history, controller)
        if history.step <= 20:
            return base
        recent = torch.stack(history.matches[-96:]).count_nonzero(0)
        pressure: Tensor = ((recent - 2) / 6).clamp(0, 1)
        return torch.lerp(base, base * 0.2, pressure)


@dataclass(frozen=True)
class Parallel:
    runtime: Runtime
    profiles: Profiles
    encoder: Encoder
    detector: Detector
    portfolio: Portfolio
    predictor: AnswerModel | None = None
    taper_layers: frozenset[int] = frozenset()
    fluency: bool = False
    atlas: Atlas | None = None

    def embeddings(self, texts: list[str]) -> tuple[Tensor, int]:
        if self.atlas is None:
            return self.encoder.encode(texts), len(texts)
        unique = list(dict.fromkeys(texts))
        vectors = self.encoder.encode(unique)
        if len(unique) == len(texts):
            return vectors, len(unique)
        index = {text: i for i, text in enumerate(unique)}
        return vectors[[index[text] for text in texts]], len(unique)

    @staticmethod
    def policy(model: Model, fluency: bool) -> Recovery:
        if model == Model.LLAMA and fluency:
            return FluentRecovery()
        sustain = 0.35 if model == Model.LLAMA else 0.55
        return Recovery(sustain, 0.8, 24, True, 0.7, 0, 16)

    @torch.inference_mode()
    def generate(self, prompts: list[Prompt], limit: int = 1024) -> Responses:
        if not prompts or not 1 <= limit <= 1024:
            raise ValueError("Expected questions within the generation budget")
        texts = [q.text for q in prompts]
        vectors, encoded = self.embeddings(texts)
        decisions = self.portfolio.select(prompts, vectors)
        if self.predictor is not None and self.predictor.model != self.portfolio.model:
            raise ValueError("Model and predictions do not match")
        forecasts = (
            self.predictor.predict(prompts, vectors)
            if self.predictor is not None
            else []
        )
        taper = (
            [d.option.layer in self.taper_layers for d in decisions]
            if self.taper_layers
            else None
        )
        targets = tuple(q.target for q in prompts)
        loop = None
        neurons = None
        if self.atlas is not None:
            loop = Regulator(targets, vectors, forecasts, self.detector)
            neurons = NeuronSteering(self.atlas, self.profiles, loop)
        feedback = (
            TokenControl.build(
                forecasts,
                self.runtime.device,
                taper=taper,
                scale=loop.scale if loop else None,
            )
            if forecasts
            else None
        )
        choices = [Choice(d.option, ()) for d in decisions]
        batch = self.runtime.encode(texts)
        if batch.content is None:
            raise ValueError("Missing chat spans")
        memory = SemanticMemory(
            self.runtime,
            self.encoder,
            len(prompts),
            corroborate=True,
            compact=loop is not None,
            regulator=loop,
        )
        guard = FutureGuard(memory, self.detector, texts, vectors, full_window=True)
        gate = GuidedProbe(
            batch.content,
            None,
            choices,
            guard,
            targets,
            policy=SemanticPolicy(continuity=True, joint=loop is not None),
            interval=memory.span if loop else None,
        )
        directions = PairDirections(
            self.runtime, self.profiles, tuple(q.pair for q in prompts)
        )
        recovery = self.policy(self.portfolio.model, self.fluency)
        run = recovery.generate(
            directions,
            batch,
            gate.options[0],
            limit,
            probe=gate,
            choices=gate.options,
            feedback=feedback,
            neurons=neurons,
        )
        traces = gate.receipts()
        if neurons is not None and loop is not None:
            for trace, trials, cells, changes in zip(
                traces,
                loop.trials,
                neurons.selected,
                neurons.changes.tolist(),
                strict=True,
            ):
                trace.update(
                    corrections=[asdict(trial) for trial in trials],
                    neurons=[asdict(cell) for cell in cells],
                    neuron_changes=changes,
                )
        if feedback is not None:
            for trace, forecast, count, total in zip(
                traces,
                forecasts,
                feedback.counts.tolist(),
                feedback.total.tolist(),
                strict=True,
            ):
                trace.update(
                    prediction=asdict(forecast),
                    quality=forecast.quality,
                    adjusted_tokens=count,
                    mean_strength=total / max(1, count),
                )
            if taper is not None:
                for trace, enabled in zip(traces, taper, strict=True):
                    trace["taper"] = enabled
        for row, d, q, gain, events in zip(
            traces, decisions, prompts, run.gains.tolist(), run.events, strict=True
        ):
            row.update(
                source=q.source,
                fluency_control=isinstance(recovery, FluentRecovery),
                repeated_steps=len(events),
                gain=gain,
                scores=d.scores,
                candidates=[o.name for o in self.portfolio.options],
            )
        work = EncodingWork(encoded, memory.encoded, memory.reused, memory.inactive)
        return Responses(self.runtime.decode(run.tokens), traces, run.tokens, work)
