import argparse
import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, time_ns

import torch

from steering.adaptive import Correction, Option
from steering.adaptive_engine import AdaptiveEngine
from steering.baselines import DiffMean, Lape
from steering.branches import Branches
from steering.competition import Corpus, Model, Submission, Track
from steering.cues import TokenCues
from steering.decoder import Precision, Runtime
from steering.effects import EffectModel, Feedback
from steering.exit_control import ExitController
from steering.experiment import Settings
from steering.forecast import Forecast
from steering.guided_probe import GuidedProbe
from steering.impact import ImpactProbe
from steering.impact_plan import ImpactPlan
from steering.moments import Profiles
from steering.monitor import Monitor
from steering.recovery import Recovery
from steering.store import Identity, PlanStore
from steering.suite import Pair, Suite

Readings = list[list[dict[str, object]]]
ExitTrace = list[list[dict[str, float]]]
ImpactTrace = list[dict[str, object]]


@dataclass(frozen=True)
class Archive:
    answers: Path
    receipts: Path

    def finished(self, key: Identity, stamp: str) -> bool:
        name = key.pair + ".json"
        path = self.answers / name
        if not path.exists():
            return False
        proof = self.receipts / name
        if not proof.is_file():
            raise ValueError(f"Unverified existing output at {path}")
        meta = json.loads(proof.read_text(encoding="utf-8"))
        if (
            meta["stamp"] != stamp
            or meta["sha256"] != hashlib.sha256(path.read_bytes()).hexdigest()
        ):
            raise ValueError(f"Changed input or output for {key.pair}")
        return True

    def publish(
        self,
        key: Identity,
        method: str,
        track: Track,
        questions: list[str],
        answers: list[str],
        stamp: str,
        gains: list[float],
        readings: Readings | None = None,
        recovery: Recovery | None = None,
        recurrences: list[list[int]] | None = None,
        exits: ExitTrace | None = None,
        impacts: ImpactTrace | None = None,
    ) -> None:
        if (
            len(questions) != len(gains)
            or len(questions) != len(answers)
            or readings is not None
            and (len(readings) != len(questions) or not all(readings))
            or (recovery is None) != (recurrences is None)
            or recurrences is not None
            and (len(recurrences) != len(questions) or readings is not None)
            or exits is not None
            and (
                len(exits) != len(questions)
                or recovery is None
                or method != "predictive"
            )
            or impacts is not None
            and (
                len(impacts) != len(questions)
                or recovery is None
                or method != "predictive"
                or exits is not None
            )
            or not questions
        ):
            raise ValueError("Incomplete generation")
        self.answers.mkdir(parents=True, exist_ok=True)
        self.receipts.mkdir(parents=True, exist_ok=True)
        name = key.pair + ".json"
        if (self.answers / name).exists():
            raise FileExistsError(self.answers / name)
        with TemporaryDirectory(dir=self.answers) as staging:
            temp = Path(staging)
            Submission(temp, track, key.model, method).write(
                key.source, key.target, questions, answers
            )
            proof: dict[str, object] = {
                "stamp": stamp,
                "identity": asdict(key),
                "sha256": hashlib.sha256(
                    (temp / name).read_bytes()
                ).hexdigest(),
            }
            if readings is None:
                proof["multipliers"] = gains
                if recovery is not None:
                    proof["recovery"] = asdict(recovery)
                    proof["recurrences"] = recurrences
                    if exits is not None:
                        proof["exit"] = exits
                    if impacts is not None:
                        proof["impact"] = impacts
            else:
                proof["prefill_multipliers"] = gains
                proof["feedback"] = readings
            (self.receipts / name).write_text(
                json.dumps(proof, indent=2, allow_nan=False), encoding="utf-8"
            )
            (temp / name).rename(self.answers / name)


@dataclass(frozen=True)
class RouteBook:
    options: dict[Pair, Option]
    feedback: dict[Pair, dict[str, object]] = field(default_factory=dict)
    recovery: dict[Pair, Recovery] = field(default_factory=dict)
    forecasts: dict[Pair, Forecast] = field(default_factory=dict)
    impacts: dict[Pair, ImpactPlan] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for pair, impact in self.impacts.items():
            if (
                pair != (impact.identity.source, impact.identity.target)
                or pair in self.forecasts
                or self.options.get(pair) != impact.option
                or self.recovery.get(pair) != impact.recovery
            ):
                raise ValueError(
                    "Impact data requires the same "
                    "steering and recovery settings"
                )
        for pair, config in self.recovery.items():
            if pair in self.feedback or pair not in self.options:
                raise ValueError(
                    "Recovery requires one unambiguous steering option"
                )
            if (
                self.options[pair].method not in {"stream", "fixed"}
                and config.sustain != 1.0
            ):
                raise ValueError("Only continuous steering can taper")
        for pair, forecast in self.forecasts.items():
            if (
                pair not in self.recovery
                or not forecast.policy.supports(self.options[pair].method)
                or (
                    forecast.policy.horizon > 1
                    and forecast.identity.model != Model.LLAMA.value
                )
                or pair != (forecast.identity.source, forecast.identity.target)
            ):
                raise ValueError(
                    "Exit control requires compatible recovery and model"
                )

    def get(self, source: str, target: str) -> Option:
        return self.options[source, target]

    @classmethod
    def read(
        cls,
        path: Path,
        model: Model,
        precision: Precision,
        pairs: list[Pair],
        method: str = "routed",
    ) -> "RouteBook":
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("method", "routed") != method:
            raise ValueError("Wrong method for these routes")
        settings = json.loads(
            path.with_name("run.json").read_text(encoding="utf-8")
        )
        if (data["model"], data["revision"], settings["precision"]) != (
            model.value,
            model.revision,
            precision.value,
        ):
            raise ValueError(
                "Wrong model, revision or precision for these routes"
            )
        options = {}
        policies: dict[Pair, dict[str, object]] = {}
        recovery: dict[Pair, Recovery] = {}
        forecasts: dict[Pair, Forecast] = {}
        impacts: dict[Pair, ImpactPlan] = {}
        for s, t in pairs:
            k = f"{s}_to_{t}"
            if k not in data["routes"]:
                raise ValueError(f"Missing route for {k}")
            options[s, t] = Option(**data["routes"][k]["option"])
            config = data["routes"][k].get("recovery")
            if config is not None:
                if method != "predictive" or set(config) - {
                    "stable",
                    "escape",
                    "patience",
                    "min_matches",
                    "short_cycles",
                } != {
                    "sustain",
                    "contrast",
                    "release",
                }:
                    raise ValueError("Invalid V7 recovery configuration")
                recovery[s, t] = Recovery(**config)
            impact = data["routes"][k].get("impact")
            if impact is not None:
                if method != "predictive" or not isinstance(impact, dict):
                    raise ValueError("Invalid impact configuration")
                impacts[s, t] = ImpactPlan.read(
                    impact, model.identity(s, t, precision)
                )
            forecast = data["routes"][k].get("exit")
            if forecast is not None:
                if method != "predictive" or not isinstance(forecast, dict):
                    raise ValueError("Invalid V7 exit configuration")
                forecasts[s, t] = Forecast.read(
                    forecast, model.identity(s, t, precision)
                )
            policy = data["routes"][k].get("feedback")
            if policy is not None:
                fixed = DiffMean.for_model(model)
                if method != "predictive" or options[s, t] != Option(
                    "fixed", fixed.layer, fixed.strength
                ):
                    raise ValueError(
                        "Feedback requires the calibrated reference direction"
                    )
                policies[s, t] = EffectModel.read(
                    policy, torch.device("cpu")
                ).export()
        return cls(options, policies, recovery, forecasts, impacts)


@dataclass(frozen=True)
class Campaign:
    runtime: Runtime
    model: Model
    profiles: Profiles
    fingerprint: str
    plans: PlanStore
    method: str
    routes: RouteBook | None
    reference: DiffMean | Lape | None
    archive: Archive
    batch: int
    precision: Precision
    limit: int

    @staticmethod
    def track(suite: Suite, pair: Pair) -> Track:
        names = ["t3", "t2", "t1"] if suite.name == "all" else [suite.name]
        for name in names:
            track = Track(name, suite.destination)
            if pair in track.pairs():
                return track
        raise ValueError("Pair outside the requested tracks")

    def stamp(self, key: Identity, track: Track, questions: list[str]) -> str:
        data: dict[str, object] = {
            "identity": asdict(key),
            "method": self.method,
            "track": asdict(track),
            "questions": questions,
            "batch": self.batch,
            "limit": self.limit,
            "profiles": self.fingerprint,
        }
        if self.routes is not None:
            data["option"] = asdict(self.routes.get(key.source, key.target))
            if (key.source, key.target) in self.routes.impacts:
                data["impact"] = asdict(
                    self.routes.impacts[key.source, key.target]
                )
            if (key.source, key.target) in self.routes.recovery:
                recovery = asdict(self.routes.recovery[key.source, key.target])
                for setting in (
                    "min_matches",
                    "patience",
                    "escape",
                    "short_cycles",
                ):
                    if not recovery[setting]:
                        recovery.pop(setting)
                data["recovery"] = recovery
            if (key.source, key.target) in self.routes.feedback:
                data["feedback"] = self.routes.feedback[key.source, key.target]
            if (key.source, key.target) in self.routes.forecasts:
                forecast = asdict(
                    self.routes.forecasts[key.source, key.target]
                )
                if forecast["policy"]["horizon"] == 1:
                    forecast["policy"].pop("horizon")
                if not forecast["policy"]["filtered"]:
                    forecast["policy"].pop("filtered")
                if forecast["policy"]["preview"] is None:
                    forecast["policy"].pop("preview")
                data["exit"] = forecast
            data["plan"] = hashlib.sha256(
                self.plans.path(key).read_bytes()
            ).hexdigest()
        if isinstance(self.reference, DiffMean):
            data["diffmean"] = asdict(self.reference)
        return hashlib.sha256(
            json.dumps(data, sort_keys=True).encode()
        ).hexdigest()

    @torch.inference_mode()
    def generate(
        self,
        key: Identity,
        questions: list[str],
        readings: Readings | None = None,
        recurrences: list[list[int]] | None = None,
        exits: ExitTrace | None = None,
        impacts: ImpactTrace | None = None,
    ) -> tuple[list[str], list[float]]:
        responses: list[str] = []
        multipliers: list[float] = []
        decoder = self.runtime.decoder
        correction = None
        feedback = None
        forecast = None
        probe = None
        cues = None
        rule = None
        horizon = 0
        engine = None
        if self.routes is not None:
            impact = self.routes.impacts.get((key.source, key.target))
            if impact is not None:
                if (
                    key != impact.identity
                    or self.method != "predictive"
                    or self.limit != 1024
                ):
                    raise ValueError(
                        "Impact estimation requires the "
                        "calibrated generation settings"
                    )
                rule = impact.build(self.runtime.device, questions)
                horizon = impact.horizon
                if impact.adaptation is not None:
                    engine = AdaptiveEngine.load(
                        self.runtime,
                        key.target,
                        impact.adaptation,
                        rule,
                        impact.refinement,
                    )
            forecast = self.routes.forecasts.get((key.source, key.target))
            if forecast is not None:
                if key != forecast.identity or self.method != "predictive":
                    raise ValueError("Incompatible forecast")
                probe = forecast.build(
                    self.runtime.device, len(self.runtime.tokenizer), questions
                )
                if forecast.policy.filtered:
                    cues = TokenCues.load(
                        self.runtime.tokenizer,
                        probe.table[:, 0],
                        key.source,
                        key.target,
                    )
            params = self.routes.feedback.get((key.source, key.target))
            if params is not None:
                feedback = Feedback(
                    EffectModel.read(params, self.runtime.device)
                )
            plan = self.plans.resolve(key, self.runtime.device)
            correction = Correction(
                self.runtime, self.profiles, key.source, key.target, plan
            )
        for start in range(0, len(questions), self.batch):
            stop = start + self.batch
            batch_questions = questions[start:stop]
            if feedback is not None:
                runner = Branches(
                    self.runtime,
                    self.profiles,
                    key.source,
                    key.target,
                    DiffMean.for_model(self.model),
                )
                continuation = runner.generate(
                    batch_questions, feedback, self.limit
                )
                responses.extend(self.runtime.decode(continuation.tokens))
                multipliers.extend(continuation.frames[0].scale.tolist())
                if readings is not None:
                    readings.extend(continuation.readings())
                continue
            tokens = self.runtime.encode(batch_questions)
            if self.routes is not None and correction is not None:
                option = self.routes.get(key.source, key.target)
                recovery = self.routes.recovery.get((key.source, key.target))
                if recovery is None:
                    ids, gains = correction.generate(
                        tokens, option, self.limit
                    )
                else:
                    watch = (
                        ExitController(probe, forecast.policy, cues)
                        if forecast is not None and probe is not None
                        else None
                    )
                    gate: ImpactProbe | None = None
                    choices = None
                    if engine is not None:
                        adaptive = engine.probe(batch_questions, tokens)
                        gate = adaptive
                        choices = adaptive.options
                    elif rule is not None:
                        if tokens.content is None:
                            raise ValueError("Missing question mask")
                        gate = ImpactProbe(tokens.content, rule, horizon)
                    run = recovery.generate(
                        correction,
                        tokens,
                        option,
                        self.limit,
                        watch,
                        probe=gate,
                        choices=choices,
                    )
                    if gate is not None and impacts is not None:
                        if isinstance(gate, GuidedProbe):
                            impacts.extend(gate.receipts())
                        else:
                            impacts.extend(
                                asdict(item) for item in gate.records()
                            )
                    if watch is not None and exits is not None:
                        exits.extend(watch.readings())
                    ids, gains = run.tokens, run.gains
                    if recurrences is not None:
                        recurrences.extend(run.events)
                multipliers.extend(gains.tolist())
            elif self.reference is not None:
                with self.reference.intervene(
                    decoder, self.profiles, key.source, key.target
                ):
                    ids = decoder.generate(tokens, self.limit)
                multipliers.extend([1.0] * len(ids))
            else:
                raise ValueError("Missing intervention method")
            responses.extend(self.runtime.decode(ids))
        return responses, multipliers

    def run(
        self, suite: Suite, pairs: list[Pair], data: Corpus, out: Path
    ) -> None:
        for i, pair in enumerate(pairs, 1):
            source, target = pair
            key = self.model.identity(source, target, self.precision)
            track = self.track(suite, pair)
            questions = data.lines(source)
            stamp = self.stamp(key, track, questions)
            if self.archive.finished(key, stamp):
                print("Verified", key.pair, flush=True)
                continue
            with Monitor(out).stage(key.pair):
                start = monotonic()
                torch.cuda.reset_peak_memory_stats(self.runtime.device)
                readings: Readings | None = (
                    []
                    if self.routes is not None and pair in self.routes.feedback
                    else None
                )
                recovery = (
                    self.routes.recovery.get(pair)
                    if self.routes is not None
                    else None
                )
                recurrences: list[list[int]] | None = (
                    [] if recovery is not None else None
                )
                exits: ExitTrace | None = (
                    []
                    if self.routes is not None
                    and pair in self.routes.forecasts
                    else None
                )
                impacts: ImpactTrace | None = (
                    []
                    if self.routes is not None and pair in self.routes.impacts
                    else None
                )
                replies, gains = self.generate(
                    key, questions, readings, recurrences, exits, impacts
                )
                self.archive.publish(
                    key,
                    self.method,
                    track,
                    questions,
                    replies,
                    stamp,
                    gains,
                    readings,
                    recovery,
                    recurrences,
                    exits,
                    impacts,
                )
                info = {
                    "pair": key.pair,
                    "answers": len(replies),
                    "seconds": monotonic() - start,
                    "peak_bytes": torch.cuda.max_memory_allocated(
                        self.runtime.device
                    ),
                }
                (out / key.pair / "generation.json").write_text(
                    json.dumps(info, indent=2), encoding="utf-8"
                )
                print(i, len(pairs), info, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, type=Model)
    parser.add_argument("--precision", type=Precision, default=Precision.BF16)
    parser.add_argument(
        "--method",
        required=True,
        choices=["routed", "predictive", "diffmean", "lape"],
    )
    parser.add_argument("--profiles", required=True, type=Path)
    parser.add_argument("--plans", type=Path, default=Path("plans"))
    parser.add_argument("--routes", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--reports", required=True, type=Path)
    parser.add_argument("--questions-dir", required=True, type=Path)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument(
        "--track", required=True, choices=["t1", "t2", "t3", "all"]
    )
    parser.add_argument(
        "--t3-target", default="ja", choices=["ja", "de", "ru"]
    )
    parser.add_argument("--source")
    parser.add_argument("--target")
    parser.add_argument("--batch", type=int, default=35)
    parser.add_argument("--limit", type=int, default=1024)
    args = parser.parse_args()
    model: Model = args.model
    suite = Suite(args.track, args.t3_target)
    pairs = [
        p
        for p in suite.pairs()
        if args.source in (None, p[0]) and args.target in (None, p[1])
    ]
    if not pairs or (args.method in {"routed", "predictive"}) != (
        args.routes is not None
    ):
        raise ValueError(
            "Check language selection and supply routes only for V6 or V7"
        )
    Settings(
        model, args.precision, Campaign.track(suite, pairs[0]), args.batch
    ).validate_limit(args.limit)
    device = torch.device("cuda", args.device)
    root = args.reports / str(time_ns())
    with Monitor(root).stage("setup"):
        profiles = Profiles.load(args.profiles, model, args.precision, device)
        fingerprint = hashlib.sha256(args.profiles.read_bytes()).hexdigest()
        runtime = Runtime.load(
            model.value, model.revision, args.precision, device
        )
        routes = None
        reference: DiffMean | Lape | None = None
        if args.method in {"routed", "predictive"}:
            routes = RouteBook.read(
                args.routes, model, args.precision, pairs, args.method
            )
        elif args.method == "diffmean":
            reference = DiffMean.for_model(model)
        else:
            reference = Lape(Lape.select(profiles.rates))
        archive = Archive(args.out, args.reports / "receipts")
        job = Campaign(
            runtime,
            model,
            profiles,
            fingerprint,
            PlanStore(args.plans),
            args.method,
            routes,
            reference,
            archive,
            args.batch,
            args.precision,
            args.limit,
        )
        (root / "run.json").write_text(
            json.dumps(
                vars(args)
                | {"revision": model.revision, "fingerprint": fingerprint},
                default=str,
                indent=2,
            ),
            encoding="utf-8",
        )
    job.run(suite, pairs, Corpus(args.questions_dir), root)


if __name__ == "__main__":
    main()
