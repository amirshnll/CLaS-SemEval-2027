from pathlib import Path

import pytest
import torch

from steering.calibration import Plan
from steering.controller import Actuator
from steering.features import Protection
from steering.policy import Action, Alternatives, LanguageProbe, Policy
from steering.store import Identity, PlanStore


class TestStore:
    @staticmethod
    def plan() -> Plan:
        actuator = Actuator(
            Alternatives(
                torch.rand(4, 5), LanguageProbe(torch.rand(5), -0.123456), 2.0
            ),
            Protection(torch.empty(0, 5)),
        )
        policy = Policy.fit(
            torch.randn(4, 6), torch.randn(4), torch.zeros(4, len(Action))
        )
        return Plan(2, actuator, policy)

    def test_roundtrip_and_revision_check(self, tmp_path: Path) -> None:
        key = Identity("org/model", "a" * 40, "en", "fa", "fp16")
        plan = self.plan()
        store = PlanStore(tmp_path)
        store.save(key, plan)
        restored = store.load(key, torch.device("cpu"))
        assert restored.index == 2
        assert torch.equal(restored.policy.gain, plan.policy.gain)
        assert (
            restored.actuator.options.probe.bias
            == plan.actuator.options.probe.bias
        )
        with pytest.raises(ValueError, match="identity"):
            store.load(
                Identity("org/model", "b" * 40, "en", "fa", "fp16"),
                torch.device("cpu"),
            )
        with pytest.raises(ValueError):
            store.load(
                Identity("org/model", "a" * 40, "en", "fa", "bf16"),
                torch.device("cpu"),
            )

    def test_rejects_bad_codes(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError):
            Identity("x", "a" * 40, "../", "fa", "fp16")

    def test_rejects_nonfinite_plans(self, tmp_path: Path) -> None:
        bad = self.plan()
        bad.policy.gain[0, 0] = float("nan")
        with pytest.raises(ValueError):
            PlanStore(tmp_path).save(
                Identity("org/model", "a" * 40, "en", "fa", "fp16"), bad
            )
