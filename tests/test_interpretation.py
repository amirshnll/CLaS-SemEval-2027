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
        {
            16: Reading(0.1, scale, scale / 2),
            25: Reading(0.0, scale / 4, scale / 8),
        },
    )


def test_match_surviving_questions_and_measure_output_separately() -> None:
    rows = [observation(i, f) for i in range(3) for f in (1.0, 0.5, 1.5)]
    rows[2] = observation(0, 1.5, False)
    rows[5] = replace(
        rows[5], tokens=19, readings={16: Reading(0.1, 1.5, 0.75)}
    )
    rows[6:] = [
        replace(x, active=False, tokens=9, readings={}) for x in rows[6:]
    ]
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


def test_audit_rejects_repeated_unpaired_and_inconsistent_observations() -> (
    None
):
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


def triplet(
    index: int, margin: float, risk: float, best: float
) -> list[Observation]:
    return [
        replace(
            observation(index, f, f == best),
            readings={16: Reading(margin, f, 0.0, 0.03, risk)},
        )
        for f in (1.0, 0.5, 1.5)
    ]


def test_match_opposite_actions_without_reusing_questions() -> None:
    rows = (
        triplet(0, 0.2, 0.95, 0.5)
        + triplet(1, 0.2, 0.1, 1.5)
        + triplet(2, 0.201, 0.2, 1.0)
        + triplet(3, -0.5, 0.99, 1.5)
    )
    contrast = PulseAudit(16).contrast(rows[::-1])
    assert contrast.active == 4
    assert contrast.matches == [(0, 1)]
    assert contrast.reduction_at_high_risk == 1
    assert contrast.increase_at_high_risk == 0
    assert contrast == PulseAudit(16).contrast(rows)


def test_match_on_pre_action_state_independent_of_winner() -> None:
    rows = triplet(0, 0.1, 0.9, 1.5) + triplet(1, 0.1, 0.2, 0.5)
    contrast = PulseAudit(16).contrast(rows)
    assert contrast.increase_at_high_risk == 1
    assert contrast.matches == [(0, 1)]
    assert PulseAudit(16).contrast(triplet(0, 0.1, 0.9, 0.5)).matches == []
    with pytest.raises(ValueError):
        PulseAudit(16).contrast(rows[:-1])
    rows[1] = replace(
        rows[1], readings={16: Reading(0.9, 0.5, 0.0, 0.03, 0.9)}
    )
    with pytest.raises(ValueError):
        PulseAudit(16).contrast(rows)


def test_matching_respects_language_margin_and_excludes_risk_ties() -> None:
    rows = triplet(0, 0.1, 0.9, 0.5) + triplet(1, 0.1, 0.9, 1.5)
    assert not PulseAudit(16).contrast(rows).matches
    for i in range(3):
        rows[i] = replace(
            rows[i], readings={16: Reading(0.1, 0.5, 0.0, 0.7, 0.2)}
        )
    assert not PulseAudit(16).contrast(rows).matches


def test_audit_replays_live_feedback_steps_and_rejects_changed_settings() -> (
    None
):
    from steering.effects import EffectModel
    from steering.interpretation import FeedbackAudit
    from tests.test_effects import sample

    data = sample()
    audit = FeedbackAudit(EffectModel.fit(data))
    readings: list[list[dict[str, object]]] = [
        [
            {"step": 0, "scale": 1.0},
            {"step": 16, "features": data.states[0].tolist(), "scale": 0.5},
        ],
        [{"step": 64, "features": data.states[-1].tolist(), "scale": 1.5}],
        [{"step": 0, "scale": 1.0}],
    ]
    counts = audit.explain(readings)
    assert counts["0.5"] == {"selected": 1, "small_gain": 1}
    assert counts["1.5"] == {"selected": 1, "small_gain": 1}
    readings[0][-1]["scale"] = 1.0
    with pytest.raises(ValueError):
        audit.explain(readings)
