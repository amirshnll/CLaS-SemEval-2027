import pytest

from steering.meaning import Fidelity
from steering.ranking import Assessment, Ranking, Setting


def evidence(hit: bool, value: float) -> Assessment:
    return Assessment(hit, Fidelity(value, value * 0.1, 0.0, 0.0, False))


def test_balances_target_language_and_answer_fidelity() -> None:
    setting = Setting(12, 16, 1.0, 4)
    bad = Ranking(setting, (evidence(True, 0.2), evidence(True, 0.1)))
    copied = Ranking(setting, (evidence(False, 1), evidence(False, 1)))
    good = Ranking(setting, (evidence(True, 0.96), evidence(False, 0.9)))
    assert good.score > bad.score > copied.score
    assert good.rate == 0.5
    assert good.specificity == 1


def test_prefers_lower_dose_and_keeps_distinct_layers() -> None:
    rows = (evidence(True, 1.0), evidence(True, 0.9))
    small = Ranking(Setting(12, 16, 1.0, 4), rows)
    large = Ranking(Setting(12, 16, 1.0, 4, 0.5), rows)
    other = Ranking(Setting(15, 16, 1.2, 6), rows)
    assert Ranking.best([large, small, other], 2) == [small, other]
    assert Ranking.best([large, small], 2) == [small, large]


def test_prompt_major_order_and_misaligned_scores() -> None:
    configs = [Setting(10, 16, 1.0, 4), Setting(10, 16, 1.5, 4)]
    items = [evidence(i % 2 == 1, 1.0) for i in range(6)]
    assert [r.rate for r in Ranking.group(configs, items)] == [0, 1]
    with pytest.raises(ValueError):
        Ranking.group(configs, items[:-1])
    with pytest.raises(ValueError):
        Ranking.group(configs, [])
    with pytest.raises(ValueError):
        Setting(5, 16, float("nan"), 4)
