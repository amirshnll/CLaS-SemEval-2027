from dataclasses import replace

import pytest

from steering.interpretation import Observation, PulseAudit, Reading
from steering.meaning import Fidelity
from steering.ranking import Assessment


def observation(index: int, scale: float, hit: bool = True) -> Observation:
    row = Assessment(hit, Fidelity(0.9, 0.12, 0, 0.1, False))
    return Observation(
        index,
        scale,
        True,
        100,
        row,
        {16: Reading(0.1, scale, scale / 2), 25: Reading(0.0, scale / 4, scale / 8)},
    )


def test_persistence_matches_surviving_questions_and_measures_actual_output_separately() -> (
    None
):
    rows = [observation(i, f) for i in range(3) for f in (1.0, 0.5, 1.5)]
    rows[2] = observation(0, 1.5, False)
    rows[5] = replace(rows[5], tokens=19, readings={16: Reading(0.1, 1.5, 0.75)})
    rows[6:] = [replace(x, active=False, tokens=9, readings={}) for x in rows[6:]]
    result = PulseAudit(16).compare(rows[::-1], 1.5)
    assert result.n == 2
    assert result.language == -0.5
    assert result.repetition == pytest.approx(0.0)
    assert result.length == pytest.approx(-40.5)
    assert result.readings[16].n == 2
    assert result.readings[16].after == pytest.approx(0.5)
    assert result.readings[16].before == pytest.approx(0.0)
    assert result.readings[25].n == 1
    assert result.readings[25].downstream == pytest.approx(0.0625)
    assert result.readings[32].n == 0
    assert result.readings[32].downstream is None


def test_audit_rejects_repeated_unpaired_and_inconsistent_observations() -> None:
    row = observation(1, 1)
    reduced = observation(1, 0.5)
    for group in (
        [row],
        [row, row, reduced],
        [row, replace(reduced, active=False)],
        [row, replace(reduced, readings={})],
    ):
        with pytest.raises(ValueError):
            PulseAudit(16).compare(group, 0.5)
