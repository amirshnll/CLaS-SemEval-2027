from unittest.mock import Mock, patch

import pytest
import torch

from steering.adaptive import Option
from steering.decoder import Tokens
from steering.impact import ImpactProbe
from steering.recovery import Recovery
from tests.models import TestModels


def test_mixed_interventions_match_their_separate_layers_and_strengths() -> (
    None
):
    torch.manual_seed(77)
    decoder = TestModels.decoder("llama", 64)
    assert decoder.model.generation_config is not None
    decoder.model.generation_config.eos_token_id = None
    correction = Mock()
    correction.runtime.device = torch.device("cpu")
    correction.runtime.decoder = decoder
    axes = torch.eye(16)
    correction.difference.side_effect = lambda layer: axes[layer]
    ids = torch.tensor([[1, 2, 3], [7, 4, 5], [2, 4, 3]])
    batch = Tokens(ids, torch.ones_like(ids), ids.gt(0))
    gains = {
        0: torch.tensor([0.6, 0.7, 0.9]),
        1: torch.tensor([1.3, 1.1, 1.2]),
    }
    correction.gains.return_value = gains
    options = [
        Option("stream", 0, 0.7),
        Option("stream", 1, 1.2),
        Option("stream", 0, 2.1),
    ]
    recovery = Recovery(contrast=0.0)
    separate = [
        recovery.generate(correction, batch, option, 12).tokens[i]
        for i, option in enumerate(options)
    ]
    mixed = recovery.generate(
        correction, batch, options[0], 12, choices=options
    )
    assert torch.equal(mixed.tokens, torch.stack(separate))
    assert mixed.gains.tolist() == pytest.approx([0.6, 1.1, 0.9])
    for invalid in [
        options[:1],
        [options[0], options[1], Option("scaled", 0, 1.0)],
    ]:
        with pytest.raises(ValueError):
            recovery.generate(
                correction, batch, options[0], 12, choices=invalid
            )


def test_preview_resumes_each_rows_selected_stream() -> None:
    decoder = TestModels.decoder("llama", 32)
    assert decoder.model.generation_config is not None
    decoder.model.generation_config.eos_token_id = None
    with torch.no_grad():
        decoder.model.get_submodule("lm_head").get_parameter("weight").zero_()
    correction = Mock()
    correction.runtime.device = torch.device("cpu")
    correction.runtime.decoder = decoder
    correction.difference.return_value = torch.ones(16)
    correction.gains.return_value = {0: torch.ones(2)}
    ids = torch.tensor([[1, 2, 3], [4, 2, 1]])
    batch = Tokens(ids, torch.ones_like(ids), ids.gt(0))
    options = [Option("stream", 0, 0.7), Option("stream", 0, 1.2)]
    recovery = Recovery(contrast=0.0, escape=0.7, min_matches=16)
    gate = ImpactProbe(ids.gt(0), horizon=8)
    with patch.object(Recovery, "stream", wraps=recovery.stream) as calls:
        recovery.generate(
            correction, batch, options[0], 76, probe=gate, choices=options
        )
    assert len(calls.call_args_list) == 2
    assert calls.call_args_list[1].args[2][:, 0].tolist() == pytest.approx(
        [0.7, 0.7, 1.2, 1.2]
    )
