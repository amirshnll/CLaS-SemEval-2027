import pytest
import torch

from steering.rivals import Rival, RivalAudit


def test_the_competitor_changes_only_the_matching_direction_at_equal_norm() -> None:
    centers = torch.eye(4)
    rival = Rival(centers, 0, 1, 2)
    states = centers.clone()
    correction = rival.updates(states, 5.0)
    base = (centers[1] - centers[0]) * 5 / 2**0.5
    assert torch.allclose(correction.norm(dim=1), torch.full((4,), 5.0))
    assert torch.allclose(correction[[0, 1, 3]], base.expand(3, -1))
    assert correction[2, 2] < 0
    assert correction[2, 1] > 0
    assert torch.equal(states, centers)
    with pytest.raises(ValueError):
        Rival(centers, 0, 1, 1)


def test_controlled_differences_count_new_failures_and_separate_other_languages() -> (
    None
):
    audit = RivalAudit("en", "mt", "it")
    result = audit.transfers(
        ["it", "it", "mt", "en", "it", "it", "it", "it"],
        ["mt", "en", "it", "mt", "unk", "fr", "it", "mt"],
    )
    assert result == {
        "target": 2,
        "source": 1,
        "rival": 1,
        "unknown": 1,
        "other": 1,
        "lost_target": 1,
    }
    with pytest.raises(ValueError):
        audit.transfers(["mt"], [])


def test_a_poor_language_probe_cannot_authorize_suppression() -> None:
    reference = torch.eye(4)
    rival = Rival(reference, 0, 1, 2)
    assert rival.validate([x.repeat(5, 1) for x in reference]) == [1.0] * 4
    with pytest.raises(ValueError):
        rival.validate([reference[2].repeat(5, 1) for _ in reference])
    with pytest.raises(ValueError):
        rival.validate([reference])
