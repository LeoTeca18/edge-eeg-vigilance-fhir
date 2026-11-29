"""Dashboard must not tell the user to adjust the headband when the only
reason a window is indeterminate is that the pause model does not apply
to the source (live/synthetic ThinkGear feature space)."""

import json

from dashboard.view_model import STATE_NO_MODEL, parse_fhir_observation, signal_quality_indicator


def _obs(notes, usable=False):
    comp = {"code": {"coding": [{"code": "quality-gate-status"}]},
            "valueCodeableConcept": {"coding": [{"code": "usable" if usable else "IND"}]}}
    data = {"resourceType": "Observation", "component": [comp],
            "meta": {"tag": [{"system": "https://brainpause.example.org/fhir/CodeSystem/brainpause",
                              "code": "device-live"}]}}
    if notes:
        data["note"] = [{"text": "Quality gate: " + "; ".join(notes)}]
    return json.dumps(data)


NA = "Vigilance model not applicable to feature space 'tgam_asic_fp1'"


def test_model_not_applicable_only_is_not_a_signal_problem():
    p = parse_fhir_observation(_obs([NA]))
    assert p["vigilance_state"] == STATE_NO_MODEL
    assert p["model_applicable"] is False and p["signal_problem"] is False
    assert signal_quality_indicator(p)["level"] == "no-model"


def test_contact_problem_still_reported_on_live_source():
    p = parse_fhir_observation(_obs(["Poor electrode contact (200 > 50.0)", NA]))
    assert p["vigilance_state"] == "No reliable signal"
    assert p["signal_problem"] is True
    assert signal_quality_indicator(p)["level"] != "no-model"


def test_replay_window_unchanged():
    p = parse_fhir_observation(_obs([], usable=True))
    assert p["model_applicable"] is True and p["signal_problem"] is False
    assert p["vigilance_state"] == "Steady"
