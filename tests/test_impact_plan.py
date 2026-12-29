import json
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import MagicMock, Mock

import pytest
import torch

from steering.adaptive import Option
from steering.campaign import Archive, Campaign, RouteBook
from steering.competition import Model, Track
from steering.decoder import Precision, Tokens
from steering.impact_plan import ImpactPlan
from steering.recovery import Recovery
from steering.response_effect import Observation
from steering.retuning import Retuning
from tests.models import TestModels
from tests.test_response_effect import sample


def trained() -> ImpactPlan:
    rows = tuple(sample(i) for i in range(28))
    return ImpactPlan(
        Model.LLAMA.identity("de", "sw", "fp16"),
        Option("fixed", 0, 0.5),
        Recovery(contrast=0.0, escape=0.7, min_matches=16),
        tuple(x.question for x in rows)
        + (Observation.fingerprint("excluded"),),
        rows,
    )


def test_plan_round_trip_checks_the_training_population_and_treatment(
    tmp_path: Path,
) -> None:
    plan = trained()
    key = plan.identity
    data = plan.route()
    Retuning.save(tmp_path, Model.LLAMA, Precision.FP16, {key.pair: data})
    path = tmp_path / "routes.json"
    routes = RouteBook.read(
        path, Model.LLAMA, Precision.FP16, [("de", "sw")], "predictive"
    )
    loaded = routes.impacts["de", "sw"]
    assert loaded == plan
    assert loaded.build(torch.device("cpu"), ["fresh"]).questions == tuple(
        x.question for x in plan.rows
    )
    for seen in (" EXCLUDED ", "frage   2"):
        with pytest.raises(ValueError, match="overlap"):
            loaded.build(torch.device("cpu"), [seen])
    for field, value in [
        ("option", asdict(Option("fixed", 0, 0.7))),
        ("recovery", asdict(Recovery(escape=0.35))),
    ]:
        document = json.loads(path.read_text())
        document["routes"][key.pair] = data | {field: value}
        path.write_text(json.dumps(document))
        with pytest.raises(ValueError):
            RouteBook.read(
                path, Model.LLAMA, Precision.FP16, [("de", "sw")], "predictive"
            )
    with pytest.raises(ValueError):
        replace(plan, questions=plan.questions[1:])
    with pytest.raises(ValueError):
        replace(plan, identity=Model.AYA.identity("de", "sw", "fp16"))
    with pytest.raises(ValueError):
        replace(plan, recovery=Recovery())


def test_campaign_checks_leakage_before_generation_and_reports_each_decision(
    tmp_path: Path,
) -> None:
    plan = trained()
    pair = ("de", "sw")
    key = plan.identity
    runtime = MagicMock()
    runtime.decoder = TestModels.decoder("llama", 64)
    runtime.device = torch.device("cpu")
    tokens = torch.tensor([[3, 4, 5]])
    runtime.encode.return_value = Tokens(
        tokens, torch.ones_like(tokens), tokens > 0
    )
    runtime.decode.return_value = ["jibu"]
    profiles = Mock()
    plans = Mock()
    path = tmp_path / "plan"
    path.write_text("test")
    plans.path.return_value = path
    routes = RouteBook(
        {pair: plan.option},
        recovery={pair: plan.recovery},
        impacts={pair: plan},
    )
    job = Campaign(
        runtime,
        Model.LLAMA,
        profiles,
        "v",
        plans,
        "predictive",
        routes,
        None,
        Archive(tmp_path / "answers", tmp_path / "receipts"),
        1,
        Precision.FP16,
        1024,
    )
    with pytest.raises(ValueError, match="overlap"):
        job.generate(key, ["frage 0"])
    runtime.encode.assert_not_called()
    ordinary = replace(job, routes=replace(routes, impacts={}))
    assert job.stamp(key, Track("t2"), ["q"]) != ordinary.stamp(
        key, Track("t2"), ["q"]
    )
    from unittest.mock import patch

    with (
        patch(
            "steering.adaptive.Correction.difference",
            return_value=torch.ones(16),
        ),
        patch.object(
            runtime.decoder, "generate", wraps=runtime.decoder.generate
        ) as generate,
    ):
        decisions: list[dict[str, object]] = []
        job.generate(key, ["new question", "another"], impacts=decisions)
        assert generate.call_count == 2
        assert len(decisions) == 2
        assert all("applied" in x and "step" in x for x in decisions)
