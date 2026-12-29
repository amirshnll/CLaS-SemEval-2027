import json
import math
import re
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import cast

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import Tensor

from steering.calibration import Plan
from steering.controller import Actuator
from steering.features import Protection
from steering.policy import Alternatives, LanguageProbe, Policy
from steering.prefix import Prefix


@dataclass(frozen=True)
class Identity:
    model: str
    revision: str
    source: str
    target: str
    precision: str

    def __post_init__(self) -> None:
        if not all(
            re.fullmatch("[a-z]{2}", code)
            for code in (self.source, self.target)
        ):
            raise ValueError("Invalid language code")
        if not re.fullmatch("[a-f0-9]{40}", self.revision):
            raise ValueError("Pin the model to a full commit hash")
        if self.precision not in {"bf16", "fp16"}:
            raise ValueError("Unsupported precision")

    @property
    def pair(self) -> str:
        return f"{self.source}_to_{self.target}"


@dataclass(frozen=True)
class PlanStore:
    root: Path

    def path(self, key: Identity) -> Path:
        model = re.sub(r"[^a-zA-Z0-9_-]", "_", key.model)
        return self.root / model / f"{key.pair}.safetensors"

    @staticmethod
    def _checked(tensors: dict[str, Tensor]) -> dict[str, Tensor]:
        if not all(torch.isfinite(value).all() for value in tensors.values()):
            raise ValueError("Non-finite model data")
        return tensors

    def save(self, key: Identity, plan: Plan) -> None:
        path = self.path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        options = plan.actuator.options
        metadata = {
            "identity": json.dumps(asdict(key), sort_keys=True),
            "layer": str(plan.index),
            "bias": str(options.probe.bias),
            "limit": str(options.limit),
            "schema": "1",
        }
        tensors = {
            "normal": options.probe.normal,
            "vectors": options.vectors,
            "basis": plan.actuator.protection.basis,
            "center": plan.policy.center,
            "scale": plan.policy.scale,
            "drift": plan.policy.drift,
            "gain": plan.policy.gain,
        }
        if plan.prefix is not None:
            self._validate(plan.prefix)
            if plan.prefix.lead is not None:
                raise ValueError(
                    "Use a compact plan for a template transition"
                )
            metadata["prefix_layer"] = str(plan.prefix.layer)
            metadata["prefix_steps"] = str(plan.prefix.steps)
            metadata["prefix_context"] = str(plan.prefix.context)
            if plan.prefix.context:
                metadata["schema"] = "2"
            tensors["prefix"] = plan.prefix.vector
        if not math.isfinite(options.limit) or not math.isfinite(
            options.probe.bias
        ):
            raise ValueError("Invalid steering parameters")
        self._write(path, metadata, tensors)

    @staticmethod
    def _validate(prefix: Prefix) -> None:
        if (
            prefix.layer < 0
            or prefix.steps < 1
            or prefix.vector.ndim != 1
            or not prefix.vector.numel()
            or not math.isfinite(prefix.context)
            or (
                prefix.lead is not None
                and (
                    prefix.lead.ndim != 2
                    or not prefix.lead.numel()
                    or prefix.lead.size(-1) != prefix.vector.numel()
                )
            )
        ):
            raise ValueError("Invalid prefix plan")

    def save_prefix(self, key: Identity, prefix: Prefix) -> None:
        self._validate(prefix)
        path = self.path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = {
            "schema": "prefix",
            "identity": json.dumps(asdict(key), sort_keys=True),
            "layer": str(prefix.layer),
            "steps": str(prefix.steps),
            "context": str(prefix.context),
        }
        data = {"prefix": prefix.vector}
        if prefix.lead is not None:
            data["lead"] = prefix.lead
            meta["schema"] = "transition"
        self._write(path, meta, data)

    def _write(
        self, path: Path, metadata: dict[str, str], tensors: dict[str, Tensor]
    ) -> None:
        data = self._checked(
            {
                name: value.detach().cpu().contiguous()
                for name, value in tensors.items()
            }
        )
        with NamedTemporaryFile(dir=path.parent, delete=False) as file:
            staging = Path(file.name)
        try:
            save_file(data, str(staging), metadata=metadata)
            staging.replace(path)
        finally:
            staging.unlink(missing_ok=True)

    def load(self, key: Identity, device: torch.device) -> Plan:
        result = self.resolve(key, device)
        if isinstance(result, Prefix):
            raise TypeError("A controller is required for this operation")
        return result

    def resolve(self, key: Identity, device: torch.device) -> Plan | Prefix:
        open_plan = cast(Callable[..., safe_open], safe_open)
        with open_plan(
            str(self.path(key)), framework="pt", device="cpu"
        ) as file:
            meta = file.metadata() or {}
            if meta.get("schema") not in {
                "1",
                "2",
                "prefix",
                "transition",
            } or json.loads(meta.get("identity", "{}")) != asdict(key):
                raise ValueError(
                    "Plan identity does not match model, "
                    "revision, languages or precision"
                )
            names = file.keys()
            data = self._checked(
                {name: file.get_tensor(name) for name in names}
            )
        weights = {name: value.to(device) for name, value in data.items()}
        if meta["schema"] in {"prefix", "transition"}:
            prefix = Prefix(
                int(meta["layer"]),
                int(meta["steps"]),
                weights["prefix"],
                float(meta["context"]),
                weights["lead"] if meta["schema"] == "transition" else None,
            )
            self._validate(prefix)
            return prefix
        probe = LanguageProbe(weights["normal"], float(meta["bias"]))
        options = Alternatives(weights["vectors"], probe, float(meta["limit"]))
        policy = Policy(
            weights["center"],
            weights["scale"],
            weights["drift"],
            weights["gain"],
        )
        initial = None
        if "prefix" in weights:
            initial = Prefix(
                int(meta["prefix_layer"]),
                int(meta["prefix_steps"]),
                weights["prefix"],
                float(meta.get("prefix_context", "0")),
            )
        return Plan(
            int(meta["layer"]),
            Actuator(options, Protection(weights["basis"])),
            policy,
            initial,
        )
