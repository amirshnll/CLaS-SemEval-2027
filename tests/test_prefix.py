from pathlib import Path

import pytest
import torch
from torch import nn

from steering.calibration import Plan
from steering.controller import Actuator, Controller
from steering.decoder import Tokens
from steering.features import Protection
from steering.policy import Action, Alternatives, LanguageProbe, Policy
from steering.prefix import Prefix, Search
from steering.store import Identity, PlanStore
from tests.models import TestModels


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
        prefix = Prefix(2, 3, torch.ones(2), 0.5)
        options = Alternatives(
            torch.rand(4, 2), LanguageProbe(torch.ones(2), 0.0), 1
        )
        policy = Policy.fit(
            torch.ones(2, 6), torch.zeros(2), torch.zeros(2, len(Action))
        )
        plan = Plan(
            0, Actuator(options, Protection(torch.empty(0, 2))), policy, prefix
        )
        stored.save(key, plan)
        copy = stored.load(key, torch.device("cpu"))
        assert copy.prefix is not None
        assert torch.equal(copy.prefix.vector, prefix.vector)
        assert copy.prefix.context == 0.5
        assert copy.prefix.steps == 3 and copy.prefix.layer == 2

    def test_selection_rejects_repeated_output_and_prefers_lower_cost(
        self,
    ) -> None:
        scores = Search.score(
            torch.tensor(
                [[[1, 2, 1, 2], [4, 4, 4, 4], [4, 5, 6, 7], [4, 5, 6, 7]]]
            ),
            torch.tensor([0.0, -1.0, -1.0, 0.0, 1.0, 1.0, 1.0, 1.0]),
            0,
            torch.tensor([0.0, 1.0, 1.0, 2.0]),
        )
        assert scores.argmax() == 2
        assert scores[2] > scores[1]
        assert scores[0] == 0

    def test_controller_yields_to_prefix(self) -> None:
        options = Alternatives(
            torch.rand(4, 2), LanguageProbe(torch.ones(2), 0.0), 1
        )
        actuator = Actuator(options, Protection(torch.empty(0, 2)))
        controller = Controller(actuator, None, Action.DIFFMEAN, skip=2)
        x = torch.ones(1, 2)
        assert not controller(x).any()
        assert not controller(x).any()
        assert controller(x).any()

    def test_each_prompt_has_equal_weight_across_uneven_batches(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        decoder = TestModels.decoder("cohere2", 16)

        def generate(batch: Tokens, limit: int) -> torch.Tensor:
            variants = torch.tensor([[[1, 2], [3, 4]], [[3, 4], [1, 2]]])
            return variants[batch.ids[::2, 0]].flatten(0, 1)

        monkeypatch.setattr(decoder, "generate", generate)
        search = Search(
            decoder,
            torch.tensor([0.0, -1.0, -1.0, 1.0, 1.0]),
            strengths=(0.0, 1.0),
        )
        first = Tokens(torch.zeros(2, 1, dtype=torch.long), torch.ones(2, 1))
        last = Tokens(torch.ones(1, 1, dtype=torch.long), torch.ones(1, 1))
        delta = torch.ones(16)
        prefix, scores = search.evaluate(0, delta, [first, last])
        assert scores.tolist() == pytest.approx([0.0, 2 / 3 - 0.04])
        assert torch.equal(prefix.vector, delta)
        _, reversed_scores = search.evaluate(0, delta, [last, first])
        assert torch.allclose(scores, reversed_scores)
        with pytest.raises(ValueError, match="calibration"):
            search.evaluate(0, delta, [])
