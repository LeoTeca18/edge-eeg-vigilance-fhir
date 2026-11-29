"""Unit tests for the FHIR builder (R4 target, validated with fhir.resources.R4B).

Coverage:
    1. Device built with the R4/R4B shape (``deviceName``), not the R5 shape.
    2. Observation for usable, indeterminate, quality-not-measured, missing and
       non-finite values; every JSON payload re-parsed with the R4B models.
    3. FHIR invariants that the pydantic models do not enforce: obs-6 on the
       root and on every component, obs-7, id syntax, data-absent-reason codes,
       canonical terminology URLs, LOINC only on relative band power.
    4. Mandatory provenance (meta.tag + method; HTEST for synthetic data).
    5. Local codes exist in fhir/CodeSystem-brainpause.json; committed examples
       match the builder output.
"""

import json
import math
import re
from pathlib import Path

import pytest
from fhir.resources.R4B import get_fhir_model_class
from fhir.resources.R4B.codesystem import CodeSystem
from fhir.resources.R4B.device import Device as DeviceR4B
from fhir.resources.R4B.observation import Observation as ObservationR4B

from src.decision_layer import AlertDecisionResult
from src.fhir_builder import (
    LOCAL_CODE_SYSTEM,
    LOCAL_CODES,
    build_fhir_device,
    build_fhir_observation,
    observation_to_json,
    resolve_source_type,
)
from src.quality_gate import QualityEvaluation, QualityGateResult

ROOT = Path(__file__).resolve().parent.parent
FHIR_ID = re.compile(r"^[A-Za-z0-9\-\.]{1,64}$")
ALLOWED_SYSTEMS = {
    LOCAL_CODE_SYSTEM,
    "http://loinc.org",
    "http://unitsofmeasure.org",
    "http://terminology.hl7.org/CodeSystem/observation-category",
    "http://terminology.hl7.org/CodeSystem/data-absent-reason",
    "http://terminology.hl7.org/CodeSystem/v3-ObservationInterpretation",
    "http://terminology.hl7.org/CodeSystem/v3-Confidentiality",
    "http://terminology.hl7.org/CodeSystem/v3-ActReason",
}
# terminology.hl7.org CodeSystem data-absent-reason (v2.0.0)
DATA_ABSENT_REASON_CODES = {
    "unknown", "asked-unknown", "temp-unknown", "not-asked", "asked-declined", "masked",
    "not-applicable", "unsupported", "as-text", "error", "not-a-number", "negative-infinity",
    "positive-infinity", "not-performed", "not-permitted",
}
LOINC_RELATIVE_POWER = {"60848-9", "60849-7", "60850-5", "60851-3"}
VALUE_KEYS = ("valueQuantity", "valueCodeableConcept", "valueBoolean", "valueString", "valueInteger")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _quality(status=QualityGateResult.USABLE, reasons=None):
    return QualityEvaluation(status=status, reasons=reasons or [], contact_quality=0.0, imu_motion=0.1)


def _window(**extra):
    base = {
        "timestamp": "2026-11-30T21:00:00+00:00",
        "window_id": 1,
        "p_vigilance_drop": 0.85,
        "alpha_theta_ratio": 0.65,
    }
    base.update(extra)
    return base


def _codings(obj):
    """Yields every Coding dict nested anywhere in a resource dict."""
    if isinstance(obj, dict):
        if "system" in obj and "code" in obj:
            yield obj
        for value in obj.values():
            yield from _codings(value)
    elif isinstance(obj, list):
        for item in obj:
            yield from _codings(item)


def _component(data, code):
    for comp in data["component"]:
        if code in [c["code"] for c in comp["code"]["coding"]]:
            return comp
    return None


def assert_valid_r4(data):
    """Structural (R4B models) + invariant checks for an Observation dict."""
    ObservationR4B.model_validate(data)
    assert FHIR_ID.match(data["id"])
    assert data["status"] in {"registered", "preliminary", "final", "amended"}
    # obs-6 on the root and on every component
    has_root_value = any(k in data for k in VALUE_KEYS)
    assert not (has_root_value and "dataAbsentReason" in data)
    root_codes = {(c["system"], c["code"]) for c in data["code"]["coding"]}
    for comp in data.get("component", []):
        values = [k for k in VALUE_KEYS if k in comp]
        assert len(values) + ("dataAbsentReason" in comp) == 1, comp
        if "dataAbsentReason" in comp:
            for coding in comp["dataAbsentReason"]["coding"]:
                assert coding["code"] in DATA_ABSENT_REASON_CODES
        # obs-7: a component must not repeat Observation.code (with a value)
        comp_codes = {(c["system"], c["code"]) for c in comp["code"]["coding"]}
        assert not (comp_codes & root_codes)
        loinc = [c["code"] for c in comp["code"]["coding"] if c["system"] == "http://loinc.org"]
        if loinc:
            assert set(loinc) <= LOINC_RELATIVE_POWER
            local = [c["code"] for c in comp["code"]["coding"] if c["system"] == LOCAL_CODE_SYSTEM]
            assert local and local[0].startswith("relative-band-power-")
    for coding in _codings(data):
        assert coding["system"] in ALLOWED_SYSTEMS, coding["system"]
        if coding["system"] == LOCAL_CODE_SYSTEM:
            assert coding["code"] in LOCAL_CODES
    # provenance is mandatory and consistent
    tags = [t["code"] for t in data["meta"]["tag"] if t["system"] == LOCAL_CODE_SYSTEM]
    assert len(tags) == 1
    assert data["method"]["coding"][0]["code"] == tags[0]
    assert data["subject"]["reference"].startswith("Patient/")
    assert data["device"]["reference"].startswith("Device/")


def _build_json(window, quality=None, **kwargs):
    obs = build_fhir_observation(window, quality or _quality(), **kwargs)
    data = json.loads(observation_to_json(obs))
    assert_valid_r4(data)
    return data


# ---------------------------------------------------------------------------
# Device
# ---------------------------------------------------------------------------
def test_build_fhir_device():
    device = build_fhir_device(device_id="tgam-01", manufacturer="NeuroSky", model_name="TGAM Headband")
    assert device.id == "tgam-01"
    assert device.manufacturer == "NeuroSky"
    assert device.status == "active"


def test_device_uses_r4_shape_and_validates():
    data = json.loads(observation_to_json(build_fhir_device(source_type="device-live")))
    DeviceR4B.model_validate(data)
    assert data["deviceName"] == [{"name": "TGAM Single-Channel EEG", "type": "user-friendly-name"}]
    assert "name" not in data  # R5-only element
    assert data["meta"]["tag"][0]["code"] == "device-live"


def test_device_rejects_unknown_source_type():
    with pytest.raises(ValueError):
        build_fhir_device(source_type="hospital")


# ---------------------------------------------------------------------------
# Observation content
# ---------------------------------------------------------------------------
def test_build_fhir_observation_usable_window():
    decision = AlertDecisionResult(
        trigger_alert=True, reason="Sustained drop detected", sustained_seconds=30,
        alerts_in_last_hour=1, in_refractory=False, budget_exceeded=False,
    )
    obs = build_fhir_observation(
        _window(vigilance_state_label="vigilant"), _quality(), decision, user_id="user-42", device_id="tgam-01"
    )
    assert obs.status == "preliminary"
    assert obs.subject.reference == "Patient/user-42"
    assert obs.device.reference == "Device/tgam-01"
    assert len(obs.component) == 5

    data = json.loads(observation_to_json(obs))
    assert_valid_r4(data)
    assert data["resourceType"] == "Observation"
    assert _component(data, "model-vigilance-state")["valueCodeableConcept"]["coding"][0]["code"] == "vigilant"
    assert _component(data, "quality-gate-status")["valueCodeableConcept"]["coding"][0]["code"] == "usable"
    assert _component(data, "alert-triggered")["valueBoolean"] is True
    p = _component(data, "p-vigilance-drop")["valueQuantity"]
    assert p == {"value": 0.85, "unit": "1", "system": "http://unitsofmeasure.org", "code": "1"}


def test_build_fhir_observation_indeterminate_window():
    """Rejected window: kept, quality value 'indeterminate' (text IND), numbers withheld."""
    data = _build_json(
        _window(window_id=2, p_vigilance_drop=0.9, alpha_theta_ratio=0.4, raw_alpha=1.0, raw_theta=2.0),
        _quality(QualityGateResult.INDETERMINATE, ["Poor contact quality"]),
        user_id="user-42", device_id="tgam-01",
    )
    assert data["status"] == "preliminary"
    quality = _component(data, "quality-gate-status")
    assert quality["valueCodeableConcept"]["coding"][0]["code"] == "indeterminate"
    assert quality["valueCodeableConcept"]["text"] == "IND"
    assert quality["interpretation"][0]["coding"][0]["code"] == "IND"
    assert "dataAbsentReason" not in quality  # obs-6: it has a value
    for code in ("p-vigilance-drop", "alpha-theta-ratio", "band-power-alpha", "band-power-theta"):
        comp = _component(data, code)
        assert "valueQuantity" not in comp
        assert comp["dataAbsentReason"]["coding"][0]["code"] == "error"
    assert _component(data, "model-vigilance-state") is None
    assert "Poor contact quality" in data["note"][0]["text"]


def test_quality_not_measured_uses_data_absent_reason():
    data = _build_json(_window(), quality_measured=False, source_type="session-replay")
    quality = _component(data, "quality-gate-status")
    assert "valueCodeableConcept" not in quality
    assert quality["dataAbsentReason"]["coding"][0]["code"] == "not-performed"
    assert _component(data, "p-vigilance-drop")["valueQuantity"]["value"] == 0.85


def test_quality_not_measured_can_come_from_window():
    data = _build_json(_window(quality_measured=False))
    assert _component(data, "quality-gate-status")["dataAbsentReason"]["coding"][0]["code"] == "not-performed"


def test_missing_and_non_finite_values_are_not_fabricated():
    window = {"timestamp": "2026-11-30T21:00:00+00:00", "window_id": 3, "alpha_theta_ratio": float("nan")}
    data = _build_json(window)
    assert _component(data, "p-vigilance-drop")["dataAbsentReason"]["coding"][0]["code"] == "not-performed"
    assert _component(data, "alpha-theta-ratio")["dataAbsentReason"]["coding"][0]["code"] == "not-a-number"
    assert ": NaN" not in json.dumps(data)  # no bare (invalid JSON) NaN number


def test_relative_band_power_uses_loinc_and_sums_to_one():
    window = _window(raw_delta=4e-11, raw_theta=2e-11, raw_alpha=1.5e-11, raw_beta=2.5e-11, total_band_power=1e-10)
    data = _build_json(window)
    expected = {"60850-5": 0.4, "60851-3": 0.2, "60848-9": 0.15, "60849-7": 0.25}
    found = {}
    for comp in data["component"]:
        for coding in comp["code"]["coding"]:
            if coding["system"] == "http://loinc.org":
                found[coding["code"]] = comp["valueQuantity"]["value"]
    assert found.keys() == expected.keys()
    for code, value in expected.items():
        assert math.isclose(found[code], value, rel_tol=1e-6)
    assert math.isclose(sum(found.values()), 1.0, rel_tol=1e-6)
    assert _component(data, "band-power-delta")["valueQuantity"]["code"] == "[arb'U]"


def test_no_loinc_without_total_power():
    data = _build_json(_window(raw_alpha=8.0, raw_theta=14.0))
    assert not [c for c in _codings(data) if c["system"] == "http://loinc.org"]
    assert _component(data, "band-power-alpha")["valueQuantity"]["value"] == 8.0


# ---------------------------------------------------------------------------
# Provenance and subject
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("source", ["device-live", "session-replay", "simulated"])
def test_provenance_tag_and_method(source):
    data = _build_json(_window(), source_type=source)
    assert data["meta"]["tag"][0]["code"] == source
    security = {s["code"] for s in data["meta"]["security"]}
    assert "R" in security
    assert ("HTEST" in security) == (source == "simulated")


def test_default_provenance_never_claims_live_device():
    assert resolve_source_type(_window()) == "simulated"
    assert resolve_source_type(_window(session_id="P01_S001_20261101")) == "session-replay"
    assert resolve_source_type(_window(source_type="device-live")) == "device-live"
    assert resolve_source_type(_window(), "device-live") == "device-live"
    with pytest.raises(ValueError):
        resolve_source_type(_window(), "hospital")


def test_subject_is_pseudonymised_inside_builder(monkeypatch):
    monkeypatch.delenv("BRAINPAUSE_PSEUDONYM_KEY", raising=False)
    data = _build_json(_window(), user_id="maria.souza@example.com")
    payload = json.dumps(data)
    assert "maria" not in payload
    assert data["subject"]["reference"].startswith("Patient/anon-")
    assert data["id"].startswith("obs-anon-")


# ---------------------------------------------------------------------------
# CodeSystem and committed examples
# ---------------------------------------------------------------------------
def test_codesystem_validates_and_covers_all_local_codes():
    data = json.loads((ROOT / "fhir" / "CodeSystem-brainpause.json").read_text(encoding="utf-8"))
    CodeSystem.model_validate(data)
    assert data["url"] == LOCAL_CODE_SYSTEM
    assert data["status"] == "draft"
    codes = {c["code"] for c in data["concept"]}
    assert codes == set(LOCAL_CODES)
    assert data["count"] == len(codes)


def test_committed_examples_validate_and_match_builder():
    # Loaded by path: the installed ``fhir`` package (fhir.resources) owns the
    # import name ``fhir``, so the repository folder is not importable as such.
    import importlib.util

    spec = importlib.util.spec_from_file_location("bp_fhir_examples", ROOT / "fhir" / "generate_examples.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    files = module.expected_files()
    assert len(files) >= 7
    for path, content in files.items():
        assert path.exists(), f"missing {path}; run python fhir/generate_examples.py"
        assert path.read_text(encoding="utf-8") == content, f"{path.name} drifted; regenerate"
        data = json.loads(content)
        get_fhir_model_class(data["resourceType"]).model_validate(data)
        if data["resourceType"] == "Observation":
            assert_valid_r4(data)
