import pytest
import torch

from steering.anticipation import Preview
from steering.cues import TokenCues


def test_disjoint_scripts_suppress_numeric_and_punctuation_noise() -> None:
    evidence = torch.tensor(
        [0.98, 0.9, -0.97, -0.99, -0.91, 0.0, 0.0, 0.0, 0.0]
    )
    cues = TokenCues.build(
        ["この", "質問", " ", ".", "1", " و", " است", "水", "**"],
        evidence,
        "fa",
        "ja",
    )
    assert cues.history.tolist() == [1, 1, 0, 0, 0, -1, -1, 1, 0]
    assert cues.source.tolist() == [
        False,
        False,
        False,
        False,
        False,
        True,
        True,
        False,
        False,
    ]
    prefix = torch.tensor([[0, 1, 7, 0, 4, 3, 2, 8]])
    scores = torch.zeros(1, 9)
    scores[0, 5] = 12
    assert Preview(cues.history, 0.5, cues).risk(prefix, scores).item() > 0.99
    scores[0, 3] = 18
    assert Preview(cues.history, 0.5, cues).risk(prefix, scores).item() < 0.01


def test_shared_scripts_need_fresh_corroborating_alternatives() -> None:
    evidence = torch.tensor([0.99, 0.9, -0.98, -0.99, -0.91, 0.0, -0.8, -0.98])
    cues = TokenCues.build(
        [" kwa", " lugha", " st", " aber", " aber", ":", " oder", "ent"],
        evidence,
        "de",
        "sw",
    )
    assert cues.source.tolist() == [
        False,
        False,
        False,
        True,
        True,
        False,
        True,
        False,
    ]
    lens = Preview(cues.history, 0.5, cues)
    ids = torch.tensor(
        [[0, 1, 0, 1, 0, 1, 0, 1]] * 3 + [[3, 0, 0, 1, 0, 1, 0, 1]]
    )
    logits = torch.zeros(4, 8)
    logits[:, 3] = 12
    logits[:, 6] = 8
    logits[1, 0] = 10
    logits[2, 2] = 15
    risks = lens.risk(ids, logits)
    assert (risks > 0.5).tolist() == [True, False, False, False]
    with pytest.raises(ValueError):
        TokenCues.build(["a"], evidence, "de", "sw")
