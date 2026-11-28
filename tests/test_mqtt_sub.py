"""Tests for the MQTT FHIR-to-CSV field extraction."""

from mqtt_subscriber import fhir_observation_to_row


def test_fhir_observation_to_row_extracts_published_eeg_fields():
    payload = {
        "id": "obs-user-01-w7",
        "subject": {"reference": "Patient/user-01"},
        "effectiveDateTime": "2026-11-09T12:00:00+00:00",
        "component": [
            {"code": {"coding": [{"code": "p-vigilance-drop"}]}, "valueQuantity": {"value": 0.81}},
            {"code": {"coding": [{"code": "alpha-theta-ratio"}]}, "valueQuantity": {"value": 0.42}},
            {"code": {"coding": [{"code": "quality-gate-status"}]}, "valueCodeableConcept": {"text": "usable"}},
            {"code": {"coding": [{"code": "alert-triggered"}]}, "valueBoolean": True},
        ],
    }

    row = fhir_observation_to_row(payload, "study/user-01/eeg/observation")

    assert row["observation_id"] == "obs-user-01-w7"
    assert row["subject_id"] == "user-01"
    assert row["p_vigilance_drop"] == 0.81
    assert row["alpha_theta_ratio"] == 0.42
    assert row["quality_gate_status"] == "usable"
    assert row["alert_triggered"] is True
