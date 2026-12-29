from unittest.mock import Mock

import pytest
import torch

from steering.adaptive import Correction, Option
from steering.decoder import Runtime, Tokens
from steering.directions import PairDirections
from steering.escape import Escape
from steering.moments import Profiles
from steering.prefix import Prefix
from steering.recovery import Recovery
from tests.models import TestModels


@pytest.mark.parametrize("model", ["cohere2", "llama"])
def test_mixed_directions_match_independent_runs_and_gains(model: str) -> None:
    torch.manual_seed(195)
    rt = Runtime(TestModels.decoder(model, 64), Mock(), torch.device("cpu"))
    states = torch.randn(3, 2, 16)
    profiles = Profiles(
        ("de", "fr", "sw"),
        states,
        states,
        torch.zeros_like(states),
        states.unsqueeze(2),
        (4, 4, 4),
    )
    pairs = (("de", "sw"), ("fr", "de"), ("sw", "fr"))
    routes = PairDirections(rt, profiles, pairs)
    ids = torch.tensor([[3, 4, 1], [1, 6, 1], [8, 9, 1]])
    content = torch.tensor([[True, True, False]] * 3)
    batch = Tokens(ids, torch.ones_like(ids), content)
    choices = [Option("stream", i % 2, 1.5 + i) for i in range(3)]
    recovery = Recovery(0.55, 0.8, 24, True)
    result = recovery.generate(routes, batch, choices[0], 8, choices=choices)
    for i, (s, t) in enumerate(pairs):
        correction = Correction(rt, profiles, s, t, Prefix(0, 1, states[0, 0]))
        stop = i + 1
        b = Tokens(ids[i:stop], torch.ones_like(ids[i:stop]), content[i:stop])
        reference = recovery.generate(correction, b, choices[i], 8)
        assert torch.allclose(result.gains[i], reference.gains[0])
        assert torch.equal(result.tokens[i], reference.tokens[0])
        assert torch.allclose(
            routes.difference(0)[i], correction.difference(0)
        )
    with pytest.raises(ValueError):
        PairDirections(rt, profiles, (("fr", "fr"),))
    with pytest.raises(ValueError):
        routes.gains(b, {0})


def test_each_escape_preserves_its_own_language_component() -> None:
    axes = torch.eye(3)
    states = torch.tensor([[2.0, 4.0, 5.0], [3.0, 5.0, 2.0], [1.0, 1.0, 1.0]])
    escape = Escape(0.7)
    result = escape.adjust(states, states, axes)
    assert torch.equal(result.diag(), states.diag())
    for i in range(3):
        stop = i + 1
        assert torch.allclose(
            result[i],
            escape.adjust(states[i:stop], states[i:stop], axes[i])[0],
        )
