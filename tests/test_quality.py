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


def test_macro_score_weights_pairs_equally_when_ratings_are_unparsed() -> None:
    first = [Ballot(True, 2, 1), Ballot(True, 2, 1)]
    second = [Ballot(False, None, 2), Ballot(False, 0, None)]
    scores = Quality.macro([first, second])
    assert scores.language == 0.5
    assert scores.relevance == 0.5
    assert scores.fluency == 0.75
    assert scores.overall == pytest.approx(3 / (2 + 2 + 4 / 3))
    assert scores.missing == (1, 1)
    assert Quality.macro([first, [Ballot(True, None, None)]]).relevance == 0.5
    with pytest.raises(ValueError):
        Quality.macro([])
    with pytest.raises(ValueError):
        Quality.macro([[]])
