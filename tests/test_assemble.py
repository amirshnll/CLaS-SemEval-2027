import hashlib
import json
from pathlib import Path

import pytest
import torch

from steering.assemble import Assembly, Specialist
from steering.competition import Model
from steering.coverage import Coverage
from steering.decoder import Precision
from steering.prefix import Prefix
from steering.store import PlanStore


class TestAssembly:
    @staticmethod
    def build(tmp_path: Path) -> Assembly:
        return Assembly(
            Coverage("ja"),
            Precision.FP16,
            PlanStore(tmp_path / "llama"),
            PlanStore(tmp_path / "aya"),
        )

    def test_selects_an_override_for_just_one_model_and_pair(
        self, tmp_path: Path
    ) -> None:
        bundle = self.build(tmp_path)
        base = Prefix(4, 3, torch.ones(8))
        for model, store in (
            (Model.LLAMA, bundle.llama),
            (Model.AYA, bundle.aya),
        ):
            for s, t in bundle.coverage.pairs:
                store.save_prefix(model.identity(s, t, "fp16"), base)
        special = Specialist(
            Model.LLAMA, "en", "ja", PlanStore(tmp_path / "override")
        )
        key = Model.LLAMA.identity("en", "ja", "fp16")
        special.store.save_prefix(
            key, Prefix(7, 1, torch.ones(8), 0.0, torch.ones(4, 8))
        )
        out = PlanStore(tmp_path / "ready")
        bundle.build(out.root, [special])
        rows = json.loads((out.root / "manifest.json").read_text())
        assert len(rows) == 400
        assert sum(r["transition"] for r in rows.values()) == 1
        assert (
            out.path(key).read_bytes() == special.store.path(key).read_bytes()
        )
        aya = Model.AYA.identity("en", "ja", "fp16")
        assert out.path(aya).read_bytes() == bundle.aya.path(aya).read_bytes()
        for relative, row in rows.items():
            assert (
                row["sha256"]
                == hashlib.sha256(
                    (out.root / relative).read_bytes()
                ).hexdigest()
            )
        with pytest.raises(FileExistsError):
            bundle.build(out.root, [])
        assert (
            out.path(key).read_bytes() == special.store.path(key).read_bytes()
        )

    def test_rejects_repeated_or_unused_routes(self, tmp_path: Path) -> None:
        bundle = self.build(tmp_path)
        valid = Specialist(Model.LLAMA, "en", "fa", bundle.llama)
        invalid = Specialist(Model.LLAMA, "fa", "en", bundle.llama)
        with pytest.raises(ValueError, match="Duplicate"):
            bundle.build(tmp_path / "out", [valid, valid])
        with pytest.raises(ValueError, match="Unused"):
            bundle.build(tmp_path / "out", [invalid])
        assert not (tmp_path / "out").exists()

    def test_failed_checks_leave_no_partial_release(
        self, tmp_path: Path
    ) -> None:
        bundle = self.build(tmp_path)
        first, second = bundle.coverage.pairs[:2]
        prefix = Prefix(3, 1, torch.zeros(8))
        bundle.llama.save_prefix(Model.LLAMA.identity(*first, "fp16"), prefix)
        out = tmp_path / "final"
        with pytest.raises(FileNotFoundError):
            bundle.build(out, [])
        bundle.llama.save_prefix(Model.LLAMA.identity(*second, "bf16"), prefix)
        with pytest.raises(ValueError, match="identity"):
            bundle.build(out, [])
        assert not out.exists()
        assert {f.name for f in tmp_path.iterdir()} == {"llama"}
