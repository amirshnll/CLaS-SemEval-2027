import pytest

from steering.paired import Comparison, Estimate


def test_exact_paired_test_counts_only_disagreements() -> None:
    result = Comparison.language([False] * 10 + [True] * 2, [True] * 12)
    assert result.wins == 10 and result.losses == 0
    assert result.probability == pytest.approx(2 / 1024)
    assert result.change.delta == pytest.approx(10 / 12)
    assert result.change.lower > 0
    assert Comparison.language([True] * 5, [True] * 5).probability == 1.0


def test_clustered_bootstrap_keeps_shared_questions_together() -> None:
    first = [1.0, 0.0, 1.0, 0.0]
    second = [0.0, 1.0, 0.0, 1.0]
    result = Estimate.cluster([first, second])
    assert result.delta == result.lower == result.upper == 0.5
    assert Estimate.cluster([first]) == Estimate.cluster([first])


def test_rejects_mismatched_prompts_and_missing_values() -> None:
    with pytest.raises(ValueError):
        Comparison.language([True], [True, False])
    with pytest.raises(ValueError):
        Estimate.cluster([[1.0, 2.0], [1.0]])
    with pytest.raises(ValueError):
        Estimate.cluster([[1.0, float("nan")]])
    with pytest.raises(ValueError):
        Estimate.cluster([])
