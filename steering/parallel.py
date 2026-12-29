from collections.abc import Iterator
from dataclasses import asdict, dataclass, replace
from functools import cached_property

import torch
from torch import Tensor

from steering.adaptive import Option
from steering.answer_model import AnswerModel, Expectation
from steering.channels import Atlas
from steering.competition import Corpus, Model
from steering.decoder import Runtime
from steering.directions import PairDirections
from steering.echo_policy import EchoPolicy
from steering.exit_control import ExitController
from steering.future_guard import FutureGuard
from steering.guided_probe import GuidedProbe
from steering.joint_policy import Choice
from steering.language import Detector
from steering.meaning import Encoder
from steering.moments import Profiles
from steering.neurons import NeuronSteering
from steering.opening import BoundaryPolicy, Opening
from steering.phrase_guard import PhraseGuard
from steering.portfolio import Decision, Portfolio, Prompt
from steering.recovery import Recovery
from steering.recurrence import Recurrence
from steering.regulation import Regulator
from steering.routing import Pair
from steering.semantic_memory import SemanticMemory
from steering.semantic_policy import SemanticPolicy
from steering.token_control import Envelope, TokenControl


@dataclass(frozen=True)
class Schedule:
    corpus: Corpus
    pairs: list[Pair]

    def batches(self, size: int) -> Iterator[list[Prompt]]:
        if (
            size < 1
            or not self.pairs
            or len(set(self.pairs)) != len(self.pairs)
        ):
            raise ValueError(
                "Expected distinct language pairs and a positive batch size"
            )
        questions = {
            s: self.corpus.lines(s)
            for s in dict.fromkeys(s for s, _ in self.pairs)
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

    def include(
        self, work: "EncodingWork | None", extra: int = 0, reused: int = 0
    ) -> "EncodingWork":
        if work is None:
            raise ValueError("Missing decoding workload")
        return EncodingWork(
            self.questions + work.questions,
            self.encoded + work.encoded + extra,
            self.reused + work.reused + reused,
            self.inactive + work.inactive,
        )


@dataclass(frozen=True)
class BatchPlan:
    prompts: list[Prompt]
    vectors: Tensor
    decisions: list[Decision]
    forecasts: list[Expectation]
    boundary: list[bool]

    @property
    def options(self) -> list[Option]:
        return [
            BoundaryPolicy(q.target).option if use else d.option
            for q, d, use in zip(
                self.prompts, self.decisions, self.boundary, strict=True
            )
        ]

    def alternatives(self, rows: list[int]) -> "BatchPlan":
        return BatchPlan(
            [self.prompts[i] for i in rows],
            self.vectors[rows],
            [self.decisions[i] for i in rows],
            [self.forecasts[i] for i in rows],
            [True] * len(rows),
        )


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
    boundary: bool = False
    echo: EchoPolicy | None = None

    def __post_init__(self) -> None:
        if self.boundary and (
            self.portfolio.model != Model.LLAMA
            or not self.fluency
            or self.atlas is None
            or self.predictor is None
        ):
            raise ValueError(
                "Boundary steering requires "
                "self-correcting Llama fluency control"
            )
        if self.echo is not None and (
            not self.boundary
            or self.predictor is None
            or self.predictor.precision != self.echo.bank.precision
            or self.echo.bank.vectors.shape != self.profiles.residual.shape[1:]
            or self.echo.bank.vectors.device != self.runtime.device
            or self.echo.bank.target not in self.profiles.codes
        ):
            raise ValueError(
                "Echo control requires a compatible Llama boundary bundle"
            )

    @cached_property
    def word_guard(self) -> PhraseGuard:
        return PhraseGuard.llama(
            self.runtime.tokenizer.get_vocab(),
            int(self.runtime.decoder.model.config.vocab_size),
            self.runtime.device,
            [True],
            span=7,
            strength=0.32,
        )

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
        if self.echo is not None:
            self.echo.bank.check(texts)
        vectors, encoded = self.embeddings(texts)
        decisions = self.portfolio.select(prompts, vectors)
        if (
            self.predictor is not None
            and self.predictor.model != self.portfolio.model
        ):
            raise ValueError("Model and predictions do not match")
        forecasts = (
            self.predictor.predict(prompts, vectors)
            if self.predictor is not None
            else []
        )
        plan = BatchPlan(
            prompts, vectors, decisions, forecasts, [False] * len(prompts)
        )
        work = EncodingWork(encoded, 0, 0, 0)
        width = min(BoundaryPolicy.width, limit // 2)
        baseline: list[Opening] = []
        alternatives: dict[int, Opening] = {}
        if self.boundary and width >= 32:
            baseline, work = self._preview(plan, width, work)
            policies = [BoundaryPolicy(q.target) for q in prompts]
            rows = [
                i
                for i, policy in enumerate(policies)
                if policy.review(baseline[i])
            ]
            if rows:
                candidates, work = self._preview(
                    plan.alternatives(rows), width, work
                )
                alternatives = dict(zip(rows, candidates, strict=True))
                plan = replace(
                    plan,
                    boundary=[
                        i in alternatives
                        and policy.prefer(baseline[i], alternatives[i])
                        for i, policy in enumerate(policies)
                    ],
                )
        result = self._decode(plan, limit)
        if self.boundary:
            for i, trace in enumerate(result.traces):
                trace.update(
                    boundary_applied=plan.boundary[i],
                    initial_option=decisions[i].option.name,
                    preview_tokens=width if baseline else 0,
                    opening=asdict(baseline[i]) if baseline else None,
                    alternative=asdict(alternatives[i])
                    if i in alternatives
                    else None,
                    envelope=asdict(
                        BoundaryPolicy.envelope
                        if plan.boundary[i]
                        else Envelope()
                    ),
                )
        return replace(result, work=work.include(result.work))

    def _preview(
        self, plan: BatchPlan, limit: int, work: EncodingWork
    ) -> tuple[list[Opening], EncodingWork]:
        run = self._decode(plan, limit)
        answers, encoded = self.embeddings(run.answers)
        readings = Opening.measure(
            plan.prompts, run.answers, plan.vectors, answers, self.detector
        )
        return readings, work.include(
            run.work, encoded, len(run.answers) - encoded
        )

    def _decode(self, plan: BatchPlan, limit: int) -> Responses:
        prompts, vectors, forecasts = (
            plan.prompts,
            plan.vectors,
            plan.forecasts,
        )
        texts = [q.text for q in prompts]
        options = plan.options
        taper = (
            [o.layer in self.taper_layers for o in options]
            if self.taper_layers
            else None
        )
        targets = tuple(q.target for q in prompts)
        loop = None
        neurons = None
        if self.atlas is not None:
            loop = Regulator(targets, vectors, forecasts, self.detector)
            neurons = NeuronSteering(self.atlas, self.profiles, loop)
        batch = self.runtime.encode(texts)
        if batch.content is None:
            raise ValueError("Missing chat spans")
        envelopes = (
            [
                BoundaryPolicy.envelope if use else Envelope()
                for use in plan.boundary
            ]
            if any(plan.boundary)
            else None
        )
        guarded = [
            use and q.target == "sw"
            for q, use in zip(prompts, plan.boundary, strict=True)
        ]
        phrases = (
            replace(
                self.word_guard,
                enabled=torch.tensor(guarded, device=self.runtime.device),
            )
            if any(guarded)
            else None
        )
        feedback = (
            TokenControl.build(
                forecasts,
                self.runtime.device,
                taper=taper,
                scale=loop.scale if loop else None,
                envelopes=envelopes,
                content=batch.content,
            )
            if forecasts
            else None
        )
        choices = [Choice(option, ()) for option in options]
        memory = SemanticMemory(
            self.runtime,
            self.encoder,
            len(prompts),
            corroborate=True,
            compact=loop is not None,
            regulator=loop,
        )
        guard = FutureGuard(
            memory, self.detector, texts, vectors, full_window=True
        )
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
        echo = (
            self.echo.control(directions, limit)
            if self.echo is not None
            else None
        )
        run = recovery.generate(
            directions,
            batch,
            gate.options[0],
            limit,
            probe=gate,
            choices=gate.options,
            feedback=feedback,
            neurons=neurons,
            phrases=phrases,
            echo=echo,
        )
        traces = gate.receipts()
        if echo is not None and self.echo is not None:
            for trace, target, count in zip(
                traces, targets, echo.counts.tolist(), strict=True
            ):
                if target == self.echo.bank.target:
                    trace.update(
                        echo_layer=echo.layer,
                        echo_strength=self.echo.strength,
                        echo_steps=count,
                    )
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
            traces,
            plan.decisions,
            prompts,
            run.gains.tolist(),
            run.events,
            strict=True,
        ):
            row.update(
                source=q.source,
                fluency_control=isinstance(recovery, FluentRecovery),
                repeated_steps=len(events),
                gain=gain,
                scores=d.scores,
                candidates=[o.name for o in self.portfolio.options],
            )
        if phrases is not None:
            for trace, enabled in zip(traces, guarded, strict=True):
                if enabled:
                    trace.update(
                        phrase_span=phrases.span,
                        phrase_strength=phrases.strength,
                    )
        work = EncodingWork(0, memory.encoded, memory.reused, memory.inactive)
        return Responses(
            self.runtime.decode(run.tokens), traces, run.tokens, work
        )
