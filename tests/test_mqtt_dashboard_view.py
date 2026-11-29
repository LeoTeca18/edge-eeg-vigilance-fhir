"""Tests for the dashboard view model fed by MQTT messages (origin band, quality chip)."""

import json

from dashboard.view_model import (
    MODEL_DISCLAIMER,
    ORIGIN_TAG_SYSTEM,
    QUALITY_TAG_SYSTEM,
    inspector_view,
    origin_from_config,
    parse_fhir_observation,
    resolve_origin,
    signal_quality_indicator,
)


def _obs(tags=None, components=None, **extra):
    data = {
        "resourceType": "Observation",
        "id": "obs-u-w0",
        "subject": {"reference": "Patient/u"},
        "effectiveDateTime": "2026-11-30T21:00:00Z",
        "component": components if components is not None else [
            {"code": {"coding": [{"code": "quality-gate-status"}]},
             "valueCodeableConcept": {"coding": [{"code": "usable"}], "text": "usable"}},
            {"code": {"coding": [{"code": "p-vigilance-drop"}]}, "valueQuantity": {"value": 0.2}},
            {"code": {"coding": [{"code": "alert-triggered"}]}, "valueBoolean": False},
        ],
    }
    if tags:
        data["meta"] = {"tag": tags}
    data.update(extra)
    return json.dumps(data)


def test_origin_from_meta_tag_wins_over_config():
    parsed = parse_fhir_observation(_obs(tags=[{"system": ORIGIN_TAG_SYSTEM, "code": "live"}]))
    origin = resolve_origin(parsed, {"simulator": {"input_file": "data/x.csv"}})
    assert origin["label"] == "LIVE DEVICE"
    assert "declared by the received message" in origin["source"]


def test_origin_from_component_and_mode_key():
    comp = {"code": {"coding": [{"code": "data-origin"}]}, "valueCodeableConcept": {"coding": [{"code": "replay"}]}}
    assert parse_fhir_observation(_obs(components=[comp]))["data_origin"] == "replay"
    assert parse_fhir_observation(_obs(mode="replay"))["data_origin"] == "replay"
    assert parse_fhir_observation(_obs(mode="blind"))["data_origin"] == "live"


def test_origin_fallback_to_config_when_payload_silent():
    parsed = parse_fhir_observation(_obs())
    assert parsed["data_origin"] is None
    replay = resolve_origin(parsed, {"simulator": {"input_file": "data/cog_bci_pvt_features.csv"}})
    assert replay["label"] == "REPLAY OF RECORDED SESSION"
    assert "from gateway config" in replay["source"]
    assert resolve_origin(parsed, {"simulator": {"input_file": None}})["label"] == "SIMULATED SIGNAL"
    assert resolve_origin(None, {"source": {"type": "thinkgear"}})["label"] == "LIVE DEVICE"


def test_origin_config_source_section_overrides_simulator():
    cfg = {"source": {"type": "synthetic"}, "simulator": {"input_file": "data/x.csv"}}
    assert origin_from_config(cfg) == "simulated"


def test_quality_not_measured_unless_payload_says_so():
    silent = parse_fhir_observation(_obs())
    assert signal_quality_indicator(silent)["level"] == "not-measured"
    assert "not measured" in signal_quality_indicator(silent)["label"]

    measured = parse_fhir_observation(_obs(tags=[{"system": QUALITY_TAG_SYSTEM, "code": "measured"}]))
    assert signal_quality_indicator(measured)["level"] == "ok"

    flag = {"code": {"coding": [{"code": "signal-quality-measured"}]}, "valueBoolean": True}
    poor = {"code": {"coding": [{"code": "quality-gate-status"}]},
            "valueCodeableConcept": {"coding": [{"code": "IND"}]}}
    parsed = parse_fhir_observation(_obs(components=[flag, poor]))
    assert signal_quality_indicator(parsed)["level"] == "poor"
    assert signal_quality_indicator(None)["level"] == "waiting"


def test_state_labels_use_wellness_wording_and_threshold():
    parsed = parse_fhir_observation(_obs(), drop_threshold=0.15)
    assert parsed["vigilance_state"] == "Lower vigilance"
    assert parse_fhir_observation(_obs(), drop_threshold=0.537)["vigilance_state"] == "Steady"
    for word in ("diagnos", "patient", "clinical"):
        assert word not in MODEL_DISCLAIMER.lower()
    assert "not validated" in MODEL_DISCLAIMER.lower()


def test_inspector_hides_subject_and_malformed_payload_is_empty():
    parsed = parse_fhir_observation(_obs())
    view = inspector_view(parsed["raw"])
    assert "Patient" not in json.dumps(view)
    assert parsed["raw"]["subject"]["reference"] == "Patient/u"  # original untouched
    assert parse_fhir_observation("not json") == {}
    assert parse_fhir_observation("[1, 2]") == {}


def test_builder_provenance_tag_and_unmeasured_quality_are_read():
    import json
    from pathlib import Path
    from dashboard import view_model as vm
    obs = json.loads(Path("fhir/examples/Observation-replay-quality-not-measured.json").read_text())
    assert vm.origin_from_payload(obs) == vm.ORIGIN_REPLAY
    assert vm.quality_measured_from_payload(obs) is False
    live = json.loads(Path("fhir/examples/Observation-live-usable.json").read_text())
    assert vm.origin_from_payload(live) == vm.ORIGIN_LIVE
    assert vm.quality_measured_from_payload(live) is True


def test_calibration_window_is_usable_and_labelled():
    from dashboard import view_model as vm
    obs = {"resourceType": "Observation", "effectivePeriod": {"start": "2026-11-30T21:00:00Z"},
           "component": [
               {"code": {"coding": [{"code": "p-vigilance-drop"}]},
                "dataAbsentReason": {"coding": [{"code": "temp-unknown"}]}},
               {"code": {"coding": [{"code": "model-vigilance-state"}]},
                "valueCodeableConcept": {"coding": [{"code": "calibrating"}]}},
               {"code": {"coding": [{"code": "alert-triggered"}]}, "valueBoolean": False}]}
    import json
    parsed = vm.parse_fhir_observation(json.dumps(obs))
    assert parsed["is_usable"] is True
    assert parsed["vigilance_state"] == "Calibrating"
