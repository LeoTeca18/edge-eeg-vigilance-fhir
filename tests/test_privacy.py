"""Unit tests for the LGPD privacy module.

These tests verify that:
    1. Direct identifiers (e-mail, tax IDs, full names, bare first names) are
       pseudonymised; only allow-listed opaque formats pass through.
    2. A secret key (HMAC) changes the pseudonym; the legacy salt stays
       deterministic for backward compatibility.
    3. The FHIR Meta security tag carries HL7 v3 Confidentiality 'R' and is an
       R4B element; HTEST is available for synthetic data.
    4. Observations built by the builder carry the security tag.
"""

from fhir.resources.R4B.meta import Meta

from src.fhir_builder import build_fhir_observation
from src.privacy import (
    PSEUDONYM_KEY_ENV,
    get_fhir_lgpd_security_meta,
    get_test_data_security_coding,
    is_opaque_identifier,
    pseudonymize_identifier,
)
from src.quality_gate import QualityEvaluation, QualityGateResult


def test_pseudonymize_direct_pii(monkeypatch):
    monkeypatch.delenv(PSEUDONYM_KEY_ENV, raising=False)
    email_id = "fictitious.participant@example.com"
    tax_id = "123.456.789-00"
    name_id = "Fictitious Participant Name"

    pseudo_email = pseudonymize_identifier(email_id)
    pseudo_tax_id = pseudonymize_identifier(tax_id)
    pseudo_name = pseudonymize_identifier(name_id)

    assert pseudo_email.startswith("anon-")
    assert pseudo_tax_id.startswith("anon-")
    assert pseudo_name.startswith("anon-")
    assert "fictitious" not in pseudo_email
    assert "123" not in pseudo_tax_id
    assert "Participant" not in pseudo_name
    # Deterministic with the same (legacy) salt
    assert pseudonymize_identifier(email_id) == pseudo_email


def test_bare_first_name_is_not_passed_through(monkeypatch):
    """Regression: a single word without spaces used to be kept verbatim."""
    monkeypatch.delenv(PSEUDONYM_KEY_ENV, raising=False)
    for raw in ("alice", "john", "volunteer_b", "bob-2"):
        pseudo = pseudonymize_identifier(raw)
        assert pseudo.startswith("anon-")
        assert raw.lower() not in pseudo.lower()


def test_preserve_opaque_identifiers():
    for opaque in ("user-01", "subject-42", "sub-17", "P01", "P003", "anon-1234abcd",
                   "123e4567-e89b-12d3-a456-426614174000"):
        assert is_opaque_identifier(opaque)
        assert pseudonymize_identifier(opaque) == opaque


def test_keyed_hmac_pseudonym_differs_from_legacy(monkeypatch):
    monkeypatch.delenv(PSEUDONYM_KEY_ENV, raising=False)
    legacy = pseudonymize_identifier("alice")
    monkeypatch.setenv(PSEUDONYM_KEY_ENV, "test-only-key")
    keyed = pseudonymize_identifier("alice")
    assert keyed.startswith("anon-") and len(keyed) == len("anon-") + 12
    assert keyed != legacy
    assert pseudonymize_identifier("alice") == keyed
    # An explicit salt keeps the legacy formula even with a key present
    assert pseudonymize_identifier("alice", salt="edge-eeg-lgpd-salt") == legacy


def test_fhir_lgpd_meta_security():
    meta = get_fhir_lgpd_security_meta()
    assert isinstance(meta, Meta)  # R4B element
    assert meta.security is not None
    assert len(meta.security) == 1
    assert meta.security[0].system == "http://terminology.hl7.org/CodeSystem/v3-Confidentiality"
    assert meta.security[0].code == "R"
    assert meta.security[0].display == "Restricted"


def test_test_data_security_coding():
    coding = get_test_data_security_coding()
    assert coding.system == "http://terminology.hl7.org/CodeSystem/v3-ActReason"
    assert coding.code == "HTEST"


def test_fhir_observation_has_lgpd_meta():
    window = {
        "timestamp": "2026-10-15T12:00:00Z",
        "window_id": 1,
        "p_vigilance_drop": 0.45,
        "alpha_theta_ratio": 1.2,
    }
    quality_eval = QualityEvaluation(
        status=QualityGateResult.USABLE, reasons=[], contact_quality=0.0, imu_motion=0.1,
    )
    obs = build_fhir_observation(window=window, quality_eval=quality_eval, user_id="user-01", device_id="tgam-01")

    assert obs.meta is not None
    assert obs.meta.security is not None
    assert obs.meta.security[0].code == "R"
