from dataclasses import replace
from unittest.mock import Mock, patch

import pytest
import torch

from steering.adaptive import Option
from steering.answer_model import Expectation
from steering.competition import Model
from steering.opening import BoundaryPolicy
from steering.parallel import EncodingWork, Parallel, Responses
from steering.portfolio import Decision, Prompt


def runner() -> Parallel:
    return Parallel(
        Mock(),
        Mock(),
        Mock(),
        Mock(),
        Mock(model=Model.LLAMA),
        Mock(model=Model.LLAMA),
        fluency=True,
        atlas=Mock(),
        boundary=True,
    )


def response(answers: list[str]) -> Responses:
    n = len(answers)
    return Responses(
        answers,
        [{} for _ in answers],
        torch.ones(n, 12),
        EncodingWork(0, n, 0, 0),
    )


def test_boundary_probes_only_at_risk_rows_and_keeps_raw_final_tokens() -> (
    None
):
    engine = runner()
    prompts = [
        Prompt("de", "sw", "erster"),
        Prompt("en", "ja", "second"),
        Prompt("fr", "sw", "troisième"),
        Prompt("ru", "ko", "четвертый"),
    ]
    baseline = Option("stream", 12, 3.5)
    first = response(
        [
            "Hapa kuna habari",
            "text in English",
            "texte en français",
            "текст по русски",
        ]
    )
    alternatives = response(
        ["text in English", "Hapa kuna habari", "한국어로 동작을 확인합니다"]
    )
    final = response([" raw ", " second ", " third ", " fourth "])
    with (
        patch.object(
            engine.portfolio,
            "select",
            return_value=[Decision(baseline, (1.0,))] * 4,
        ) as select,
        patch.object(
            engine.predictor,
            "predict",
            return_value=[Expectation(0.7, 0.8, 0.7, 0.1)] * 4,
        ) as predict,
        patch.object(
            engine.encoder,
            "encode",
            side_effect=lambda texts: torch.ones(len(texts), 2),
        ),
        patch.object(
            engine.detector,
            "identify",
            side_effect=["sw", "en", "fr", "ru", "en", "sw", "ko"],
        ),
        patch.object(
            Parallel, "_decode", side_effect=[first, alternatives, final]
        ) as decode,
    ):
        result = engine.generate(prompts)
    assert select.call_count == predict.call_count == 1
    assert [c.args[1] for c in decode.call_args_list] == [
        BoundaryPolicy.width,
        BoundaryPolicy.width,
        1024,
    ]
    assert decode.call_args_list[1].args[0].prompts == prompts[1:]
    plan = decode.call_args_list[2].args[0]
    assert plan.options == [
        baseline,
        baseline,
        BoundaryPolicy("sw").option,
        BoundaryPolicy("ko").option,
    ]
    assert [t["boundary_applied"] for t in result.traces] == [
        False,
        False,
        True,
        True,
    ]
    assert result.traces[0]["alternative"] is None
    assert result.traces[1]["alternative"] is not None
    assert result.answers == final.answers and result.tokens is final.tokens
    assert result.work is not None and result.work.questions == 4
    assert result.work.encoded + result.work.reused == 18


def test_stable_answers_and_short_budgets_skip_unneeded_previews() -> None:
    engine = runner()
    prompts = [Prompt("de", "fr", "erste")]
    answer = response(["Une réponse en français"])
    with (
        patch.object(
            engine.portfolio,
            "select",
            return_value=[Decision(Option("stream", 12, 3.5), (1.0,))],
        ),
        patch.object(
            engine.predictor,
            "predict",
            return_value=[Expectation(0.7, 0.8, 0.7, 0.1)],
        ),
        patch.object(engine.encoder, "encode", return_value=torch.ones(1, 2)),
        patch.object(engine.detector, "identify", return_value="fr"),
        patch.object(Parallel, "_decode", return_value=answer) as decode,
    ):
        engine.generate(prompts, 1024)
        assert decode.call_count == 2
        decode.reset_mock()
        engine.generate(prompts, 24)
        decode.assert_called_once()


def test_boundary_feedback_requires_a_complete_llama_controller() -> None:
    engine = runner()
    for change in ("atlas", "predictor", "fluency", "portfolio"):
        with pytest.raises(ValueError, match="Llama"):
            if change == "atlas":
                replace(engine, atlas=None)
            elif change == "predictor":
                replace(engine, predictor=None)
            elif change == "fluency":
                replace(engine, fluency=False)
            else:
                replace(engine, portfolio=Mock(model=Model.AYA))
