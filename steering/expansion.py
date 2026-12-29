import argparse
import json
from dataclasses import dataclass, replace
from pathlib import Path
from shutil import copyfile, copytree

import torch

from clas.languages import HIGH, T3_TARGETS
from steering.adaptive import Correction
from steering.answer_model import AnswerModel
from steering.competition import Corpus, Model, Track
from steering.decoder import Precision, Runtime
from steering.language import Detector
from steering.meaning import Encoder
from steering.moments import Profiles
from steering.monitor import Monitor
from steering.portfolio import Portfolio
from steering.prefix import Prefix
from steering.routing import Pair, Router


@dataclass(frozen=True)
class Expansion:
    folder: Path
    out: Path
    model: Model
    precision: Precision
    device: torch.device

    @staticmethod
    def missing(pairs: tuple[Pair, ...]) -> list[Pair]:
        known = set(pairs)
        required = set(Track("t1").pairs() + Track("t2").pairs())
        groups = [Track("t3", target).pairs() for target in T3_TARGETS]
        valid = required.union(*groups)
        if (
            len(known) != len(pairs)
            or not required <= known <= valid
            or not any(set(group) <= known for group in groups)
        ):
            raise ValueError(
                "Supply both main tracks and a "
                "complete third track destination"
            )
        return [
            pair for group in groups for pair in group if pair not in known
        ]

    @classmethod
    def extend(cls, model: AnswerModel) -> AnswerModel:
        unseen = cls.missing(model.pairs)
        if not unseen:
            return model
        feature_count = model.center.numel()
        coefficients = dict(
            zip(model.pairs, model.weights[feature_count:], strict=True)
        )
        pivot = next(
            t
            for t in T3_TARGETS
            if set(Track("t3", t).pairs()) <= coefficients.keys()
        )
        additions = []
        for source, target in unseen:
            shared = [code for code in HIGH if code not in {pivot, target}]
            destination = torch.stack(
                [coefficients[s, target] for s in shared]
            ).mean(0)
            reference = torch.stack(
                [coefficients[s, pivot] for s in shared]
            ).mean(0)
            offset = coefficients[source, pivot] - reference
            additions.append(destination + 0.5 * offset)
        return replace(
            model,
            pairs=(*model.pairs, *unseen),
            weights=torch.cat((model.weights, torch.stack(additions))),
        )

    @torch.inference_mode()
    def run(self) -> None:
        self.out.mkdir(parents=True, exist_ok=False)
        monitor = Monitor(self.out)
        routes = self.folder / "routes.json"
        probes = self.folder / "probes"
        with monitor.stage("setup"):
            encoder = Encoder.load(self.device)
            base = Portfolio.load(
                self.model, self.precision, routes, probes, encoder
            )
            predictor = AnswerModel.load(
                self.folder / "answer.safetensors",
                self.model,
                self.precision,
                self.device,
            )
            if set(base.evidence) != set(predictor.pairs):
                raise ValueError("Inconsistent calibration coverage")
            extra = self.missing(predictor.pairs)
            if not extra:
                raise ValueError("All destinations are already present")
            expanded = self.extend(predictor)
            profiles = Profiles.load(
                self.folder / "profiles.safetensors",
                self.model,
                self.precision,
                self.device,
            )
            runtime = Runtime.load(
                self.model.value,
                self.model.revision,
                self.precision,
                self.device,
            )
            layer = base.options[0].layer
            plans = {
                (s, t): Correction(
                    runtime,
                    profiles,
                    s,
                    t,
                    Prefix(
                        layer,
                        1,
                        profiles.residual[profiles.index(t), layer]
                        - profiles.residual[profiles.index(s), layer],
                    ),
                )
                for s, t in extra
            }
            router = Router(
                self.model, runtime, encoder, Detector.load(), plans, 48
            )
            samples = {
                s: Corpus(probes).lines(s)
                for s in dict.fromkeys(s for s, _ in extra)
            }
        with monitor.stage("calibration"):
            trials = router.evaluate(
                {pair: list(base.options) for pair in extra}, samples, 40
            )
            data = json.loads(routes.read_text(encoding="utf-8"))
            for (s, t), reviews in trials.items():
                data["routes"][f"{s}_to_{t}"] = {
                    "screen": [r.report() for r in reviews.values()],
                    "confirm": [],
                }
            data["transferred_estimates"] = extra
            (self.out / "routes.json").write_text(
                json.dumps(data, allow_nan=False), encoding="utf-8"
            )
            copytree(probes, self.out / "probes")
            for name in ("profiles.safetensors", "neurons.json"):
                copyfile(self.folder / name, self.out / name)
            expanded.save(self.out / "answer.safetensors")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--model", type=Model, choices=[Model.LLAMA, Model.AYA], required=True
    )
    parser.add_argument("--precision", type=Precision, default=Precision.BF16)
    parser.add_argument(
        "--device", type=torch.device, default=torch.device("cuda")
    )
    Expansion(**vars(parser.parse_args())).run()


if __name__ == "__main__":
    main()
