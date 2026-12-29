from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

from steering.adaptive import Correction, Option
from steering.baselines import DiffMean
from steering.campaign import RouteBook
from steering.competition import Model
from steering.decoder import Precision, Runtime, Tokens
from steering.guard import Review
from steering.language import Detector
from steering.meaning import Encoder, Fidelity
from steering.moments import Profiles
from steering.prefix import Prefix
from steering.ranking import Assessment
from steering.retuning import Candidates, Retuning, Split
from steering.selection import Development
from tests.models import TestModels


def test_fixed_diffmean_ignores_question_gain_and_matches_the_reference() -> (
    None
):
    decoder = TestModels.decoder("llama", 32)
    runtime = Runtime(decoder, Mock(), torch.device("cpu"))
    states = torch.randn(2, 2, 16)
    profiles = Profiles(
        ("de", "sw"),
        states,
        states,
        torch.zeros_like(states),
        states.unsqueeze(2),
        (4, 4),
    )
    correction = Correction(
        runtime, profiles, "de", "sw", Prefix(0, 1, torch.ones(16))
    )
    tokens = Tokens(
        torch.tensor([[1, 2, 3], [2, 1, 4]]),
        torch.ones(2, 3, dtype=torch.long),
    )
    fixed = Option("fixed", 1, 3.0)
    with DiffMean(1, 3.0).intervene(decoder, profiles, "de", "sw"):
        expected = decoder.generate(tokens, 5)
    actual, gains = correction.generate(tokens, fixed, 5)
    assert torch.equal(actual, expected)
    assert gains.tolist() == [1.0, 1.0]


def test_shortlist_includes_routed_fixed_and_the_best_alternative() -> None:
    base = Option("base", 16, 1.0)
    alternative = Option("stream", 16, 3.5)
    fixed = Option("fixed", 20, 5.0)
    scores = {base: 0.1, Option("scaled", 16, 1.0): 0.2, alternative: 0.95}
    assert Candidates(Model.LLAMA).options(base, scores) == [
        base,
        fixed,
        alternative,
    ]
    assert Candidates(Model.LLAMA).options(alternative, scores) == [
        alternative,
        fixed,
        Option("scaled", 16, 1.0),
    ]
    with pytest.raises(ValueError):
        Candidates(Model.LLAMA).options(base, {alternative: 0.1})


def test_rejects_reused_questions_before_generation() -> None:
    questions = [f"prompt {i}" for i in range(56)]
    data = Development(questions[:28], questions[28:])
    Split(data).validate(["unseen"])
    with pytest.raises(ValueError):
        Split(data).validate([" PROMPT   17 "])
    with pytest.raises(ValueError):
        Split(Development(questions[:4], questions[4:])).validate([])


def test_small_batches_preserve_all_reference_answers() -> None:
    engine = Mock(spec=Correction)
    engine.runtime = Mock()
    runtime = engine.runtime
    runtime.encode.side_effect = lambda items: items
    runtime.decoder.generate.side_effect = lambda batch, limit: batch
    runtime.decode.side_effect = lambda batch: batch
    engine.generate.side_effect = lambda batch, option, limit: (
        batch,
        torch.ones(len(batch)),
    )
    detector = Mock(spec=Detector)
    detector.identify.return_value = "sw"
    encoder = Mock(spec=Encoder)
    compare = encoder.anchor.return_value.compare
    compare.side_effect = lambda answers, vectors: (
        [Fidelity(0.9, 0.1, 0, 0, False)] * len(answers)
    )
    runner = Retuning(engine, encoder, detector, 2)
    engine.target = "sw"
    options = [Option("base", 1, 1.0), Option("fixed", 4, 10.0)]
    prompts = ["a", "b", "c", "d", "e"]
    scores = runner.evaluate(prompts, options, 12)
    encoder.anchor.assert_called_once_with(prompts)
    assert [len(r.rows) for r in scores] == [5, 5]
    assert engine.generate.call_count == 6


def test_selects_only_after_fresh_confirmation_and_loads_the_route(
    tmp_path: Path,
) -> None:
    old, good, weak = (
        Option("base", 1, 1.0),
        Option("fixed", 4, 10.0),
        Option("stream", 4, 5.0),
    )
    row = Assessment(True, Fidelity(0.9, 0.12, 0, 0, False))
    bad = Assessment(False, row.fidelity)

    def rate(
        items: list[str], options: list[Option], limit: int
    ) -> list[Review]:
        return [
            Review(o.name, (row if o == good else bad,) * len(items))
            for o in options
        ]

    questions = Development(
        [f"s{i}" for i in range(28)], [f"c{i}" for i in range(28)]
    )
    run = Mock(spec=Retuning)
    run.evaluate.side_effect = rate
    result = Retuning.select(
        run, questions, [old, good, weak], tmp_path / "audit"
    )
    assert result["option"] == {
        "method": "fixed",
        "layer": 4,
        "strength": 10.0,
        "final": 1.0,
    }
    assert run.evaluate.call_args_list[1].args == (
        questions.confirm,
        [old, good],
        1024,
    )
    Retuning.save(tmp_path, Model.AYA, Precision.FP16, {"es_to_cs": result})
    routes = RouteBook.read(
        tmp_path / "routes.json",
        Model.AYA,
        Precision.FP16,
        [("es", "cs")],
        "predictive",
    )
    assert routes.get("es", "cs") == good
    with pytest.raises(ValueError):
        RouteBook.read(
            tmp_path / "routes.json",
            Model.AYA,
            Precision.FP16,
            [("es", "cs")],
            "routed",
        )
