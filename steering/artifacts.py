import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import cast

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import Tensor

from steering.adaptive import Option
from steering.channels import Atlas, Channel
from steering.competition import Model
from steering.meaning import Encoder
from steering.moments import Profiles
from steering.portfolio import Portfolio
from steering.sharing import Confirmation, VerifiedPortfolio


@dataclass(frozen=True)
class Archive:
    fields: dict[str, str]
    weights: dict[str, Tensor]

    def write(self, path: Path, model: Model) -> None:
        meta = {
            "model": model.value,
            "revision": model.revision,
            "encoder": Encoder.revision,
        }
        save_file(
            {k: v.contiguous() for k, v in self.weights.items()},
            str(path),
            metadata=self.fields | meta,
        )

    @classmethod
    def read(cls, path: Path, model: Model, device: torch.device) -> "Archive":
        reader = cast(Callable[..., safe_open], safe_open)
        with reader(str(path), framework="pt", device="cpu") as f:
            fields = f.metadata() or {}
            if (
                fields.get("model"),
                fields.get("revision"),
                fields.get("encoder"),
            ) != (
                model.value,
                model.revision,
                Encoder.revision,
            ):
                raise ValueError(
                    "Wrong model or encoder for steering components"
                )
            keys = f.keys()
            weights = {k: f.get_tensor(k).to(device) for k in keys}
        return cls(fields, weights)


@dataclass(frozen=True)
class Directions:
    profiles: Profiles
    atlas: Atlas

    def save(self, path: Path, model: Model, layers: tuple[int, ...]) -> None:
        p = self.profiles
        if (
            not layers
            or len(set(layers)) != len(layers)
            or min(layers) < 0
            or max(layers) >= p.gates.shape[1]
        ):
            raise ValueError("Invalid active layer inventory")
        indices = torch.tensor(
            [
                (i, c.layer, c.index)
                for i, code in enumerate(p.codes)
                for c in self.atlas.channels[code]
            ],
            dtype=torch.long,
            device=p.gates.device,
        )
        coordinates = indices.unbind(1)
        fields = {
            "codes": json.dumps(p.codes),
            "counts": json.dumps(p.counts),
            "shape": json.dumps(list(p.gates.shape)),
            "layers": json.dumps(layers),
            "channels": json.dumps(
                asdict(self.atlas)["channels"], allow_nan=False
            ),
        }
        weights = {
            "residual": p.residual,
            "boundary": p.boundary[:, layers],
            "gates": p.gates[coordinates],
            "rates": p.rates[coordinates],
        }
        Archive(fields, weights).write(path, model)

    @classmethod
    def load(
        cls, path: Path, model: Model, device: torch.device
    ) -> "Directions":
        archive = Archive.read(path, model, device)
        meta = archive.fields
        weights = archive.weights
        codes = tuple(json.loads(meta["codes"]))
        counts = tuple(json.loads(meta["counts"]))
        shape = tuple(json.loads(meta["shape"]))
        active = json.loads(meta["layers"])
        channels = json.loads(meta["channels"])
        atlas = Atlas(
            {s: tuple(Channel(**x) for x in channels[s]) for s in codes}
        )
        indices = torch.tensor(
            [
                (i, c.layer, c.index)
                for i, code in enumerate(codes)
                for c in atlas.channels[code]
            ],
            dtype=torch.long,
            device=device,
        )
        coords = indices.unbind(1)
        gates = weights["gates"].new_zeros(shape)
        gates[coords] = weights["gates"]
        rates = weights["rates"].new_zeros(shape)
        rates[coords] = weights["rates"]

        def expand(key: str) -> Tensor:
            data = weights[key]
            result = data.new_zeros((*shape[:2], *data.shape[2:]))
            result[:, active] = data
            return result

        return cls(
            Profiles(
                codes,
                weights["residual"],
                gates,
                rates,
                expand("boundary"),
                counts,
            ),
            atlas,
        )


class CalibratedRoutes:
    @staticmethod
    def save(path: Path, policy: VerifiedPortfolio) -> None:
        pairs = sorted(policy.evidence)
        codes = sorted(policy.examples)
        fields = {
            "pairs": json.dumps(pairs),
            "codes": json.dumps(codes),
            "options": json.dumps([asdict(o) for o in policy.options]),
            "excluded": json.dumps(sorted(policy.excluded)),
            "confirmed": json.dumps(
                [
                    {
                        k: asdict(c)
                        for k, c in policy.confirmation.get(p, {}).items()
                    }
                    for p in pairs
                ],
                allow_nan=False,
            ),
        }
        weights = {
            "local": torch.stack([policy.local.evidence[p] for p in pairs]),
            "transferred": torch.stack([policy.evidence[p] for p in pairs]),
            "examples": torch.stack([policy.examples[c] for c in codes]),
        }
        Archive(fields, weights).write(path, policy.model)

    @staticmethod
    def load(
        path: Path, model: Model, device: torch.device
    ) -> VerifiedPortfolio:
        archive = Archive.read(path, model, device)
        meta = archive.fields
        pairs = [(s, t) for s, t in json.loads(meta["pairs"])]
        options = tuple(Option(**row) for row in json.loads(meta["options"]))
        excluded = frozenset(json.loads(meta["excluded"]))
        examples = dict(
            zip(
                json.loads(meta["codes"]),
                archive.weights["examples"].unbind(),
                strict=True,
            )
        )
        local = dict(
            zip(pairs, archive.weights["local"].unbind(), strict=True)
        )
        transferred = dict(
            zip(pairs, archive.weights["transferred"].unbind(), strict=True)
        )
        confirmed = {
            p: {k: Confirmation(**c) for k, c in row.items()}
            for p, row in zip(
                pairs, json.loads(meta["confirmed"]), strict=True
            )
            if row
        }
        base = Portfolio(model, options, local, examples, excluded)
        return VerifiedPortfolio(
            model, options, transferred, examples, excluded, base, confirmed
        )
