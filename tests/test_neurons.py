from unittest.mock import Mock

import pytest
import torch

from steering.adaptive import Option
from steering.answer_model import Expectation
from steering.channels import Atlas, Channel
from steering.guided_probe import GuidedProbe
from steering.joint_policy import Choice
from steering.neurons import NeuronSteering
from steering.recurrence import Recurrence
from steering.regulation import Regulator
from steering.semantic_policy import SemanticPolicy
from tests.models import TestModels
from tests.test_channels import profile


def regulation() -> Regulator:
    detector = Mock()
    detector.identify.return_value = "es"
    return Regulator(
        ("de", "fr", "de"),
        torch.eye(3),
        [Expectation(0.9, 0.9, 0.8, 0)] * 3,
        detector,
    )


@pytest.mark.parametrize("architecture", ["llama", "cohere2"])
def test_direct_intervention_is_limited_to_live_target_gates(
    architecture: str,
) -> None:
    decoder = TestModels.decoder(architecture, 64)
    gate = decoder.layer(0).block.get_submodule("mlp.act_fn")
    profiles = profile()
    loop = regulation()
    neurons = NeuronSteering(Atlas.rank(profiles, 1), profiles, loop)
    h = Recurrence(3, torch.device("cpu"), set())
    x = torch.zeros(3, 1, 32)
    weights = [w.detach().clone() for w in decoder.model.parameters()]
    with (
        pytest.raises(RuntimeError, match="abort"),
        neurons.attach(decoder, h),
    ):
        assert torch.equal(gate(x.expand(-1, 4, -1)), x.expand(-1, 4, -1))
        for i in range(24):
            h.observe(torch.tensor([i, i, i]))
        assert not gate(x).any()
        loop.observe(
            h,
            [0, 1, 2],
            ["una respuesta diferente"] * 3,
            torch.eye(3),
            [0] * 3,
            24,
        )
        h.observe(torch.tensor([24] * 3))
        h.active[2] = False
        edited = gate(x)
        assert edited.nonzero().tolist() == [[0, 0, 2], [1, 0, 4]]
        assert edited[0, 0, 2] == pytest.approx(0.96 * 0.2)
        assert edited[1, 0, 4] == pytest.approx(0.95 * 0.2)
        assert neurons.changes.tolist() == [1, 1, 0]
        raise RuntimeError("abort")
    assert not gate._forward_hooks and not gate(x).any()
    assert all(
        torch.equal(w, old)
        for w, old in zip(decoder.model.parameters(), weights, strict=True)
    )


def test_preview_copies_rows_without_charging_live_neuron_counts() -> None:
    decoder = TestModels.decoder("llama", 64)
    gate = decoder.layer(0).block.get_submodule("mlp.act_fn")
    loop = regulation()
    profiles = profile()
    neurons = NeuronSteering(Atlas.rank(profiles, 1), profiles, loop)
    h = Recurrence(3, torch.device("cpu"), set())
    for i in range(24):
        h.observe(torch.tensor([i] * 3))
    loop.observe(
        h,
        [0, 1, 2],
        ["una respuesta diferente"] * 3,
        torch.eye(3),
        [0] * 3,
        24,
    )
    rows = torch.tensor([1, 1, 0, 0])
    branch = h.fork(rows)
    with neurons.attach(decoder, branch, rows):
        loop.reset()
        branch.observe(torch.tensor([24] * 4))
        result = gate(torch.zeros(4, 1, 32))
    assert result.nonzero().tolist() == [
        [0, 0, 4],
        [1, 0, 4],
        [2, 0, 2],
        [3, 0, 2],
    ]
    assert not neurons.changes.any()


def test_neurons_use_one_supported_layer_before_the_forecast_boundary() -> (
    None
):
    profiles = profile()
    atlas = Atlas(
        {
            "de": (Channel(1, 3, 0.99), Channel(0, 2, 0.7)),
            "fr": (Channel(0, 4, 0.9),),
        }
    )
    neurons = NeuronSteering(atlas, profiles, regulation())
    assert neurons.selected[0] == (Channel(0, 2, 0.7),)
    with pytest.raises(ValueError):
        NeuronSteering(
            Atlas({"de": (Channel(1, 3, 0.9),)}), profiles, regulation()
        )


def test_rollouts_do_not_extrapolate_beyond_the_next_feedback_window() -> None:
    guard = Mock()
    h = Recurrence(1, torch.device("cpu"), set())
    probe = GuidedProbe(
        torch.ones(1, 3, dtype=torch.bool),
        None,
        [Choice(Option("stream", 0, 1), ())],
        guard,
        "fr",
        policy=SemanticPolicy(continuity=True),
        interval=24,
    )
    for i in range(72):
        h.observe(torch.tensor([i]))
    h.lag.fill_(30)
    assert probe.windows(h, h.active, 1024) == [24]
    h.step = 86
    assert probe.windows(h, h.active, 1024) == [10]
    h.step = 91
    guard.memory.scan.return_value = None
    assert probe.scan(h) is None
    assert not probe.candidates(h.active).item()
    assert probe.windows(h, h.active, 1024) == [0]
