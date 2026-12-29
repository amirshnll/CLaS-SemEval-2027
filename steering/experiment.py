import json
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from time import monotonic

import torch

from steering.calibration import Calibrator
from steering.competition import Corpus, Model, Submission, Track
from steering.decoder import Precision, Runtime, Tokens
from steering.discovery import Discovery
from steering.monitor import Monitor
from steering.outcomes import Vocabulary
from steering.policy import Action
from steering.prefix import Prefix, Search
from steering.store import Identity, PlanStore


@dataclass(frozen=True)
class Settings:
    model: Model
    precision: Precision
    track: Track
    batch: int

    def __post_init__(self) -> None:
        if self.batch < 1:
            raise ValueError("Invalid batch size")

    def validate_limit(self, limit: int) -> None:
        if not 1 <= limit <= 1024:
            raise ValueError("Invalid generation limit")
        if (
            self.model != Model.SMOKE
            and self.precision == Precision.BF16
            and limit != 1024
        ):
            raise ValueError("Official generation requires 1024 new tokens")


@dataclass(frozen=True)
class Experiment:
    runtime: Runtime
    settings: Settings
    store: PlanStore
    reports: Path

    @contextmanager
    def stage(self, key: Identity, name: str) -> Iterator[None]:
        if key != self.settings.model.identity(
            key.source, key.target, self.settings.precision
        ):
            raise ValueError("Unexpected calibration identity")
        device = self.runtime.device
        with Monitor(self.reports / key.pair).stage(name):
            torch.cuda.reset_peak_memory_stats(device)
            start = monotonic()
            yield
            torch.cuda.synchronize(device)
            self.report(
                key,
                name + "/cuda",
                {
                    "device": str(device),
                    "seconds": monotonic() - start,
                    "peak_allocated_bytes": torch.cuda.max_memory_allocated(
                        device
                    ),
                    "peak_reserved_bytes": torch.cuda.max_memory_reserved(
                        device
                    ),
                },
            )

    def report(
        self, key: Identity, name: str, values: dict[str, object]
    ) -> None:
        path = self.reports / key.pair / f"{name}.json"
        path.write_text(
            json.dumps(values, indent=2, allow_nan=False), encoding="utf-8"
        )

    def batches(self, lines: list[str]) -> Iterator[Tokens]:
        size = self.settings.batch
        for offset in range(0, len(lines), size):
            stop = offset + size
            yield self.runtime.encode(lines[offset:stop])

    def contrasts(self, path: Path | None) -> tuple[Tokens, Tokens] | None:
        if path is None:
            return None
        pairs = [
            row.split("\t")
            for row in path.read_text(encoding="utf-8").splitlines()
        ]
        if not pairs or any(len(row) != 2 or not all(row) for row in pairs):
            raise ValueError("Expected two nonempty fields per contrast")
        return self.runtime.encode([a for a, _ in pairs]), self.runtime.encode(
            [b for _, b in pairs]
        )

    @torch.inference_mode()
    def prepare(
        self,
        key: Identity,
        train: Path,
        calibration: Path,
        contrasts: Path | None,
        samples: int,
        questions: int,
        horizon: int,
        layers: list[int],
    ) -> None:
        decoder = self.runtime.decoder
        with self.stage(key, "discovery"):
            left, right = Corpus(train).parallel(
                key.source, key.target, samples
            )
            raw = (
                self.runtime.encode(left, False),
                self.runtime.encode(right, False),
            )
            paired = self.contrasts(contrasts)
            words = Vocabulary.fit(
                raw[0].ids,
                raw[1].ids,
                int(decoder.model.config.vocab_size),
                list(self.runtime.tokenizer.all_special_ids),
            )
            selected = Discovery(decoder, words).find(
                self.runtime.encode(left),
                self.runtime.encode(right),
                layers,
                paired,
            )
            self.report(
                key,
                "evidence",
                {
                    "selected_layer": selected.index,
                    "effects": [asdict(e) for e in selected.evidence],
                    "protected_rank": selected.protection.basis.size(0),
                },
            )
        prompts = Corpus(calibration).lines(key.source)[:questions]
        with self.stage(key, "prefix"):
            search = Search(decoder, words.evidence)
            initial, scores = search.select(
                layers,
                raw,
                list(self.batches(prompts)),
                paired,
            )
            self.report(
                key,
                "prefix",
                {
                    "questions": len(prompts),
                    "layer": initial.layer if initial else None,
                    "steps": initial.steps if initial else 0,
                    "scales": search.strengths,
                    "scores": scores,
                },
            )
        with self.stage(key, "calibration"):
            result = Calibrator(decoder, words, selected).fit(
                self.batches(prompts), horizon, initial
            )
            self.store.save(key, result.plan)
            self.report(
                key,
                "calibration",
                {
                    "questions": len(prompts),
                    "prefixes": result.rows,
                    "mean_surrogate_gains": result.mean_gains,
                },
            )

    @torch.inference_mode()
    def generate(
        self,
        key: Identity,
        questions: Path,
        out: Path,
        limit: int = 1024,
        action: Action | None = None,
    ) -> None:
        self.settings.validate_limit(limit)
        decoder = self.runtime.decoder
        with self.stage(key, "generation"):
            plan = self.store.resolve(key, self.runtime.device)
            lines = Corpus(questions).lines(key.source)
            answers: list[str] = []
            counts: Counter[str] = Counter()
            tokens = 0
            started = monotonic()
            for batch in self.batches(lines):
                if isinstance(plan, Prefix):
                    if action is None:
                        with plan.apply(
                            decoder.layer(plan.layer).block, batch
                        ):
                            generated = decoder.generate(batch, limit)
                        counts["prefix"] += len(batch.ids) * min(
                            plan.steps, generated.size(1)
                        )
                    elif action == Action.NONE:
                        generated = decoder.generate(batch, limit)
                    else:
                        raise ValueError(
                            "This plan has no continuation controller"
                        )
                else:
                    with plan.intervene(decoder, action, batch) as controller:
                        generated = decoder.generate(batch, limit)
                    counts.update(controller.counts())
                    counts["prefix"] += controller.primed
                answers.extend(self.runtime.decode(generated))
                tokens += int(generated.ne(decoder.pad).sum())
            elapsed = monotonic() - started
            method = "adaptive" if action is None else action.name.lower()
            if action is None and isinstance(plan, Prefix):
                method = "prefix"
            Submission(out, self.settings.track, key.model, method).write(
                key.source, key.target, lines, answers
            )
            self.report(
                key,
                "generation",
                {
                    "method": method,
                    "questions": len(lines),
                    "non_padding_tokens": tokens,
                    "tokens_per_second": tokens / max(elapsed, 1e-6),
                    "elapsed_s": elapsed,
                    "action_counts_including_padding": dict(counts),
                },
            )
