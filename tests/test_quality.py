import pytest

from steering.quality import Ballot, Quality


def test_keeps_unparsed_items_out_of_the_reference_denominator() -> None:
    scores = Quality.measure([Ballot(True, 2, None), Ballot(False, 1, 2)])
    assert scores.relevance == 0.75
    assert scores.fluency == 1.0
    assert scores.language == 0.5
    assert scores.overall == pytest.approx(3 / (2 + 4 / 3 + 1))
    assert scores.missing == (0, 1)


def test_paired_resampling_recomputes_all_three_components() -> None:
    first = [Ballot(False, 2, 2)] * 10
    second = [Ballot(True, 2, 2)] * 10
    result = Quality.effect(first, second, 500)
    assert result.lower == result.upper == result.delta == 1.0
    with pytest.raises(ValueError):
        Quality.effect(first, second[1:], 500)
    with pytest.raises(ValueError):
        Ballot(True, 3, 1)
    with pytest.raises(ValueError):
        Quality.measure([])
