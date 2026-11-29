"""Unit tests for the QualityGate module.

These tests verify that the signal quality gate correctly classifies EEG
windows as USABLE or INDETERMINATE based on electrode contact quality and
IMU motion thresholds.  They cover:

    1. Clean windows that pass both checks.
    2. Windows with poor electrode contact only.
    3. Windows with excessive motion only.
    4. Windows with both artifact types simultaneously.

Each test uses explicit threshold configuration to ensure deterministic
behaviour independent of config file changes.
"""

import pytest
from src.config_loader import QualityConfig
from src.quality_gate import QualityGate, QualityGateResult


def test_quality_gate_usable_window():
    """Verifies that a window with perfect contact and minimal motion is
    classified as USABLE with zero rejection reasons.

    This is the baseline "happy path" test — it confirms that the gate
    does not produce false rejections for clean signals.
    """
    config = QualityConfig(contact_quality_max_threshold=50.0, imu_motion_max_threshold=1.5)
    gate = QualityGate(config)

    clean_window = {
        "contact_quality": 0.0,
        "imu_motion": 0.2,
    }
    result = gate.evaluate_window(clean_window)
    assert result.status == QualityGateResult.USABLE
    assert result.is_usable is True
    assert len(result.reasons) == 0


def test_quality_gate_poor_contact():
    """Verifies that a window with electrode contact quality exceeding the
    threshold is classified as INDETERMINATE.

    Poor electrode contact is the most common artifact in consumer EEG
    headbands — it occurs when the sensor lifts from the forehead or when
    skin impedance increases due to sweat.  The gate must reject these
    windows to prevent corrupted spectral features from reaching the
    decision engine.
    """
    config = QualityConfig(contact_quality_max_threshold=50.0, imu_motion_max_threshold=1.5)
    gate = QualityGate(config)

    poor_contact_window = {
        "contact_quality": 80.0,
        "imu_motion": 0.3,
    }
    result = gate.evaluate_window(poor_contact_window)
    assert result.status == QualityGateResult.INDETERMINATE
    assert result.is_usable is False
    assert any("contact quality" in r.lower() for r in result.reasons)


def test_quality_gate_excessive_motion():
    """Verifies that a window with high head/body movement is classified
    as INDETERMINATE.

    Excessive motion introduces EMG artifacts and accelerometer noise into
    the EEG signal, distorting alpha and theta band power estimates.  The
    gate must flag these windows even if electrode contact is perfect.
    """
    config = QualityConfig(contact_quality_max_threshold=50.0, imu_motion_max_threshold=1.5)
    gate = QualityGate(config)

    high_motion_window = {
        "contact_quality": 10.0,
        "imu_motion": 2.5,
    }
    result = gate.evaluate_window(high_motion_window)
    assert result.status == QualityGateResult.INDETERMINATE
    assert result.is_usable is False
    assert any("movement index" in r.lower() for r in result.reasons)


def test_quality_gate_multiple_artifacts():
    """Verifies that a window failing BOTH contact and motion checks
    records two distinct rejection reasons.

    This test ensures that the gate does not short-circuit after the first
    failed check — all checks must always run so that the full set of
    reasons is available for FHIR encoding and clinical auditing.
    """
    config = QualityConfig(contact_quality_max_threshold=50.0, imu_motion_max_threshold=1.5)
    gate = QualityGate(config)

    artifact_window = {
        "contact_quality": 120.0,
        "imu_motion": 3.0,
    }
    result = gate.evaluate_window(artifact_window)
    assert result.status == QualityGateResult.INDETERMINATE
    assert len(result.reasons) == 2


def test_quality_gate_excessive_blinks():
    """Verifies that a window with excessive blink count is classified
    as INDETERMINATE.

    Eye blinks produce large frontal EOG potentials that propagate into
    the single-channel EEG signal, distorting alpha-band power estimates.
    The gate must flag windows with too many blinks.
    """
    config = QualityConfig(
        contact_quality_max_threshold=50.0,
        imu_motion_max_threshold=1.5,
        blink_count_max_threshold=3,
        emg_power_max_threshold=30.0,
    )
    gate = QualityGate(config)

    blinky_window = {
        "contact_quality": 0.0,
        "imu_motion": 0.2,
        "blink_count": 5,
        "emg_power": 10.0,
    }
    result = gate.evaluate_window(blinky_window)
    assert result.status == QualityGateResult.INDETERMINATE
    assert result.is_usable is False
    assert any("blink count" in r.lower() for r in result.reasons)


def test_quality_gate_high_emg_power():
    """Verifies that a window with high EMG/high-beta proxy power is
    classified as INDETERMINATE.

    Jaw clenching, facial muscle tension, and teeth grinding produce
    broadband EMG noise that elevates high-beta power and corrupts
    spectral ratio calculations used for vigilance classification.
    """
    config = QualityConfig(
        contact_quality_max_threshold=50.0,
        imu_motion_max_threshold=1.5,
        blink_count_max_threshold=3,
        emg_power_max_threshold=30.0,
    )
    gate = QualityGate(config)

    tense_window = {
        "contact_quality": 5.0,
        "imu_motion": 0.3,
        "blink_count": 0,
        "emg_power": 45.0,
    }
    result = gate.evaluate_window(tense_window)
    assert result.status == QualityGateResult.INDETERMINATE
    assert result.is_usable is False
    assert any("emg" in r.lower() for r in result.reasons)



# ---------------------------------------------------------------------------
# Provenance: "not measured" is not "ok" (briefing defect 3)
# ---------------------------------------------------------------------------
import math

import numpy as np
import pandas as pd

from src.quality_gate import (
    QUALITY_FIELDS,
    QualityEvaluation,
    QualityProvenance,
    audit_quality_columns,
    is_placeholder_quality,
    unmeasured_from_audit,
)

ZERO_ROW = {"contact_quality": 0.0, "imu_motion": 0.0, "blink_count": 0, "emg_power": 0.0}
MEASURED_ROW = {"contact_quality": 0.0, "imu_motion": 0.21, "blink_count": 1, "emg_power": 12.3}


def test_measured_clean_window_is_ok():
    result = QualityGate().evaluate_window(dict(MEASURED_ROW))
    assert result.is_usable and result.is_verified
    assert result.provenance == QualityProvenance.MEASURED
    assert result.quality_label == "ok"
    assert result.unmeasured_fields == []


def test_all_zero_placeholder_is_not_measured_by_default_policy():
    result = QualityGate().evaluate_window(dict(ZERO_ROW))
    assert result.provenance == QualityProvenance.NOT_MEASURED
    assert result.quality_label == "not_measured"
    assert result.is_usable is True  # pass_unverified keeps the demo running ...
    assert result.is_verified is False  # ... but never as a silent "ok"
    assert math.isnan(result.contact_quality) and math.isnan(result.imu_motion)
    assert any("not measured" in n for n in result.notes)


def test_reject_policy_marks_unmeasured_contact_indeterminate():
    gate = QualityGate(unmeasured_policy="reject")
    result = gate.evaluate_window(dict(ZERO_ROW))
    assert result.status == QualityGateResult.INDETERMINATE
    assert any("contact not measured" in r.lower() for r in result.reasons)
    assert gate.evaluate_window(dict(MEASURED_ROW)).is_usable


def test_absent_or_none_fields_are_partial_and_not_checked():
    result = QualityGate().evaluate_window({"contact_quality": 0.0, "imu_motion": 0.2, "emg_power": None})
    assert result.provenance == QualityProvenance.PARTIAL
    assert result.unmeasured_fields == ["blink_count", "emg_power"]
    assert result.quality_label == "partially_measured"


def test_unmeasured_field_is_not_checked_even_if_value_fails():
    gate = QualityGate(unmeasured_fields=["emg_power"])
    result = gate.evaluate_window({**MEASURED_ROW, "emg_power": 999.0})
    assert result.is_usable
    assert "emg_power" in result.unmeasured_fields


def test_explicit_source_provenance_is_honoured():
    gate = QualityGate()
    r1 = gate.evaluate_window({**MEASURED_ROW, "quality_fields_measured": ["contact_quality"]})
    assert r1.measured_fields == ["contact_quality"]
    r2 = gate.evaluate_window({**MEASURED_ROW, "quality_provenance": "not_measured"})
    assert r2.provenance == QualityProvenance.NOT_MEASURED


def test_placeholder_signature_requires_all_four_zero():
    assert is_placeholder_quality(ZERO_ROW)
    assert not is_placeholder_quality({**ZERO_ROW, "emg_power": 0.5})
    assert not is_placeholder_quality({"contact_quality": 0.0})


def test_audit_of_repo_replay_csv_flags_all_quality_columns():
    df = pd.read_csv("data/cog_bci_pvt_features.csv", usecols=list(QUALITY_FIELDS))
    audit = audit_quality_columns(df)
    assert audit == {f: "constant" for f in QUALITY_FIELDS}
    assert unmeasured_from_audit(audit) == set(QUALITY_FIELDS)


def test_audit_rules_for_rows_and_constant_contact():
    rows = [{"contact_quality": 0, "imu_motion": 0.1 * i, "blink_count": i % 3, "emg_power": 10 + i} for i in range(5)]
    audit = audit_quality_columns(rows)
    assert audit["contact_quality"] == "constant"
    assert unmeasured_from_audit(audit) == set()  # perfect contact all session is plausible
    assert audit_quality_columns([{"x": 1}])["emg_power"] == "absent"


def test_end_to_end_replay_of_repo_csv_is_not_measured():
    from src.simulator import StreamSimulator

    sim = StreamSimulator(input_file="data/cog_bci_pvt_features.csv", stream_interval_seconds=0.0)
    gate = QualityGate()
    labels = {gate.evaluate_window(w).quality_label for w in sim.stream_windows(max_windows=20)}
    assert labels == {"not_measured"}


def test_raw_path_measures_contact_and_artifacts():
    from src.raw_quality import synth_window

    w = synth_window("clean", np.random.default_rng(0))
    gate = QualityGate()
    ok = gate.evaluate_window({"raw_counts": w["raw_counts"], "poor_signal_values": [0, 0, 0, 0]})
    assert ok.is_usable
    assert set(ok.measured_fields) == {"contact_quality", "blink_count", "emg_power"}
    assert ok.provenance == QualityProvenance.PARTIAL  # no IMU on the headband
    off = gate.evaluate_window({"raw_counts": w["raw_counts"], "poor_signal_values": [200] * 4})
    assert not off.is_usable and any("off_head" in r for r in off.reasons)
    unk = gate.evaluate_window({"raw_counts": w["raw_counts"]})
    assert "contact_quality" in unk.unmeasured_fields
    assert unk.raw_quality["quality_status"] == "unknown"


def test_invalid_arguments_raise():
    with pytest.raises(ValueError):
        QualityGate(unmeasured_policy="whatever")
    with pytest.raises(ValueError):
        QualityGate(unmeasured_fields=["heart_rate"])


def test_quality_evaluation_backward_compatible_constructor():
    ev = QualityEvaluation(status=QualityGateResult.USABLE, reasons=[], contact_quality=0.0, imu_motion=0.1)
    assert ev.provenance == QualityProvenance.MEASURED and ev.quality_label == "ok"
