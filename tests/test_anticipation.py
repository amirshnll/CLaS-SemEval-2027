import pytest
import torch

from steering.anticipation import LeadAudit, Preview


def test_padded_output_columns_and_tokens_have_no_language_evidence() -> None:
    preview = Preview(torch.tensor([0.0, 1.0, -1.0]), 0.5)
    ids = torch.tensor([[1] * 7 + [4], [1] * 8])
    scores = torch.tensor(
        [[0.0, 0.0, 12.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 12.0]]
    )
    values = preview.risk(ids, scores)
    assert values.tolist() == pytest.approx([1.0, 0.0], abs=0.001)
    assert len(preview.evidence) == 3


def test_preview_only_warns_when_a_target_prefix_is_about_to_change() -> None:
    table = torch.tensor([0.0, 0.9, -0.95, 0.0])
    lens = Preview(table, 0.55)
    prefix = torch.tensor(
        [[1] * 8, [2] * 8, [0] * 8, [1] * 8, [1] * 8, [1] * 8]
    )
    scores = torch.tensor(
        [[0.0, 0.0, 8.0, 0.0]] * 3
        + [[0.0, 8.0, 0.0, 0.0], [8.0, 0.0, 0.0, 0.0], [0.0, 0.0, 8.0, 0.0]]
    )
    saved = scores.clone()
    risk = lens.risk(prefix, scores)
    assert risk.tolist() == pytest.approx(
        [0.95, 0.0, 0.0, 0.0, 0.0, 0.95], abs=0.01
    )
    assert torch.equal(saved, scores)
    assert lens.alert(risk, torch.tensor([True] * 5 + [False])).tolist() == [
        True,
        False,
        False,
        False,
        False,
        False,
    ]
    with pytest.raises(ValueError):
        lens.risk(prefix, scores[:, :3])


def test_exclude_foreign_starts_and_preexisting_switches() -> None:
    lens = Preview(torch.tensor([0.0, 1.0, -1.0]), 0.5)
    prefix = torch.tensor([[1] * 7 + [2], [-1] * 8, [1] * 8])
    scores = torch.tensor([[0.0, 0.0, 12.0]] * 3)
    assert lens.risk(prefix, scores).tolist() == pytest.approx(
        [0.0, 0.0, 1.0], abs=0.001
    )
    with pytest.raises(ValueError):
        Preview(torch.tensor([0.0, float("nan")]), 0.5)
    with pytest.raises(ValueError):
        Preview(torch.tensor([0.0, 1.0]), 0.0)


def test_one_warning_per_episode_with_positive_lead_and_no_reuse() -> None:
    audit = LeadAudit(8)
    result = audit.score([5, 6, 9, 24, 41, 53], [10, 24, 45, 46], 60)
    assert result.onsets == (10, 24, 45)
    assert result.warnings == (5, 24, 41, 53)
    assert result.leads == (5, 4)
    assert result.missed == (24,)
    assert result.false_alarms == (24, 53)
    assert audit.score([9], [10], 11).leads == (1,)
    assert audit.score([10], [10], 11).leads == ()
    assert audit.score([], [], 0).leads == ()
    for alarms in [[-1], [4, 2], [9, 9], [12]]:
        with pytest.raises(ValueError):
            audit.score(alarms, [10], 11)
