from pathlib import Path

import torch
from torch import nn

from steering.calibration import Plan
from steering.controller import Actuator, Controller
from steering.features import Protection
from steering.policy import Action, Alternatives, LanguageProbe, Policy
from steering.prefix import Prefix, Search
from steering.store import Identity, PlanStore


class TestPrefix:
    def test_injects_only_during_prefix(self) -> None:
        block = nn.Identity()
        prefix = Prefix(1, 2, torch.tensor([2.0, -1.0]))
        x = torch.zeros(3, 2, 2)
        with prefix.apply(block):
            assert block(x)[0, -1].tolist() == [2.0, -1.0]
            assert block(x)[0, -1].tolist() == [2.0, -1.0]
            assert torch.equal(block(x), x)
        assert torch.equal(block(x), x)

    def test_plan_persists_prefix(self, tmp_path: Path) -> None:
        stored = PlanStore(tmp_path)
        key = Identity("x", "a" * 40, "en", "fa", "fp16")
        prefix = Prefix(2, 3, torch.ones(2))
        options = Alternatives(torch.rand(4, 2), LanguageProbe(torch.ones(2), 0.0), 1)
        policy = Policy.fit(
            torch.ones(2, 6), torch.zeros(2), torch.zeros(2, len(Action))
        )
        plan = Plan(0, Actuator(options, Protection(torch.empty(0, 2))), policy, prefix)
        stored.save(key, plan)
        copy = stored.load(key, torch.device("cpu"))
        assert copy.prefix is not None
        assert torch.equal(copy.prefix.vector, prefix.vector)
        assert copy.prefix.steps == 3 and copy.prefix.layer == 2

    def test_selection_rejects_repeated_output_and_prefers_lower_cost(self) -> None:
        scores = Search.score(
            torch.tensor([[[1, 2, 1, 2], [4, 4, 4, 4], [4, 5, 6, 7], [4, 5, 6, 7]]]),
            torch.tensor([0.0, -1.0, -1.0, 0.0, 1.0, 1.0, 1.0, 1.0]),
            0,
            torch.tensor([0.0, 1.0, 1.0, 2.0]),
        )
        assert scores.argmax() == 2
        assert scores[2] > scores[1]
        assert scores[0] == 0

    def test_controller_yields_to_prefix(self) -> None:
        options = Alternatives(torch.rand(4, 2), LanguageProbe(torch.ones(2), 0.0), 1)
        actuator = Actuator(options, Protection(torch.empty(0, 2)))
        controller = Controller(actuator, None, Action.DIFFMEAN, skip=2)
        x = torch.ones(1, 2)
        assert not controller(x).any()
        assert not controller(x).any()
        assert controller(x).any()
