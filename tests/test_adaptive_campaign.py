import json
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
import torch

from steering.campaign import Archive, Campaign, RouteBook
from steering.competition import Model
from steering.decoder import Precision, Tokens
from steering.recovery import Generation, Recovery
from tests.test_joint_effect import plan


def test_campaign_reuses_predictors_checks_overlap_and_preserves_input_order(
    tmp_path: Path,
) -> None:
    config = plan()
    pair = ("de", "sw")
    key = config.identity
    runtime = Mock()
    runtime.device = torch.device("cpu")
    runtime.decoder.depth = 32
    ids = torch.tensor([[3, 4, 5]])
    runtime.encode.return_value = Tokens(ids, torch.ones_like(ids), ids.gt(0))
    runtime.decode.side_effect = [["raw 1 "], [" raw 2"]]
    routes = RouteBook(
        {pair: config.option}, recovery={pair: config.recovery}, impacts={pair: config}
    )
    campaign = Campaign(
        runtime,
        Model.LLAMA,
        Mock(),
        "v",
        Mock(),
        "v7",
        routes,
        None,
        Archive(tmp_path / "answers", tmp_path / "receipts"),
        1,
        Precision.FP16,
        1024,
    )
    with (
        patch("steering.adaptive_engine.Encoder.load") as encode,
        patch("steering.adaptive_engine.Detector.load") as detect,
        patch.object(
            Recovery, "generate", return_value=Generation(ids, torch.ones(1), [[]])
        ) as run,
    ):
        with pytest.raises(ValueError, match="overlap"):
            campaign.generate(key, ["test 1"])
        encode.assert_not_called()
        encode.return_value.encode.side_effect = [
            torch.tensor([[1.0, 0.0, 0.0]]),
            torch.tensor([[0.0, 1.0, 0.0]]),
        ]
        traces: list[dict[str, object]] = []
        outputs, _ = campaign.generate(key, ["one", "two"], impacts=traces)
        assert outputs == ["raw 1 ", " raw 2"]
        assert [x.kwargs["choices"][0].layer for x in run.call_args_list] == [16, 15]
        assert [x.kwargs["choices"][0].strength for x in run.call_args_list] == [
            3.5,
            3.0,
        ]
        assert [
            x["choice"]["option"]["layer"] for x in json.loads(json.dumps(traces))
        ] == [16, 15]
        assert all(
            len(x["choice"]["estimates"]) == 3 for x in json.loads(json.dumps(traces))
        )
        encode.assert_called_once()
        detect.assert_called_once()
