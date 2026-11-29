"""Generates the FHIR CodeSystem and example resources under ``fhir/``.

All example values are SYNTHETIC (no participant data). Run from the
repository root:

    python fhir/generate_examples.py

``tests/test_fhir_builder.py`` regenerates these resources in memory and
fails if the committed files drift from the builder output.
"""

import json
import sys
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.decision_layer import AlertDecisionResult  # noqa: E402
from src.fhir_builder import (  # noqa: E402
    FHIR_VERSION,
    LOCAL_CODE_SYSTEM,
    LOCAL_CODES,
    SOURCE_DEVICE_LIVE,
    SOURCE_SESSION_REPLAY,
    SOURCE_SIMULATED,
    build_fhir_device,
    build_fhir_observation,
    observation_to_json,
)
from src.privacy import get_fhir_lgpd_security_meta  # noqa: E402
from src.quality_gate import QualityEvaluation, QualityGateResult  # noqa: E402

FHIR_DIR = Path(__file__).resolve().parent
EXAMPLES_DIR = FHIR_DIR / "examples"

# Definitions shown in the CodeSystem (one per local code).
_DEFINITIONS = {
    "vigilance-window": "One 1 Hz processing window of the frontal single-channel signal, summarised by "
    "the BrainPause pipeline. Wellness telemetry; not a diagnostic test.",
    "consumer-wellness-telemetry": "Category: telemetry from a consumer wellness headband, not collected "
    "under clinical supervision.",
    "p-vigilance-drop": "Probability (0-1) of the 'vigilance drop' class output by the per-session model. "
    "Model output, not a measured physiological quantity.",
    "alpha-theta-ratio": "Ratio of alpha band power to theta band power for the window (dimensionless).",
    "band-power-delta": "Delta band power as reported by the source, in source-specific arbitrary units.",
    "band-power-theta": "Theta band power as reported by the source, in source-specific arbitrary units.",
    "band-power-alpha": "Alpha band power as reported by the source, in source-specific arbitrary units.",
    "band-power-beta": "Beta band power as reported by the source, in source-specific arbitrary units.",
    "relative-band-power-delta": "Delta band power divided by total band power (delta+theta+alpha+beta). "
    "Equivalent LOINC: 60850-5.",
    "relative-band-power-theta": "Theta band power divided by total band power (delta+theta+alpha+beta). "
    "Equivalent LOINC: 60851-3.",
    "relative-band-power-alpha": "Alpha band power divided by total band power (delta+theta+alpha+beta). "
    "Equivalent LOINC: 60848-9.",
    "relative-band-power-beta": "Beta band power divided by total band power (delta+theta+alpha+beta). "
    "Equivalent LOINC: 60849-7.",
    "quality-gate-status": "Outcome of the signal quality gate for the window.",
    "usable": "Quality gate value: the window passed all configured checks.",
    "indeterminate": "Quality gate value: the window failed at least one check; derived values are withheld.",
    "model-vigilance-state": "Qualitative class output by the model for a usable window.",
    "vigilant": "Model state value: vigilant.",
    "vigilance-drop": "Model state value: vigilance drop (behavioural lapse risk), not a clinical finding.",
    "calibrating": "Model state value: the window belongs to the per-session baseline; no probability is produced.",
    "alert-triggered": "Whether the decision layer dispatched a pause suggestion for this window.",
    SOURCE_DEVICE_LIVE: "Provenance: acquired live from the headband during the session.",
    SOURCE_SESSION_REPLAY: "Provenance: replayed from a previously recorded session file (timestamps are "
    "replay time unless stated otherwise).",
    SOURCE_SIMULATED: "Provenance: produced by the synthetic signal generator; no person was recorded.",
}


def build_codesystem() -> Dict[str, Any]:
    missing = set(LOCAL_CODES) - set(_DEFINITIONS)
    if missing:
        raise RuntimeError(f"Missing CodeSystem definitions for: {sorted(missing)}")
    return {
        "resourceType": "CodeSystem",
        "id": "brainpause",
        "url": LOCAL_CODE_SYSTEM,
        "version": "0.1.0",
        "name": "BrainPauseCodes",
        "title": "BrainPause local codes (provisional)",
        "status": "draft",
        "experimental": True,
        "date": "2026-11-28",
        "publisher": "BrainPause seminar team (PPGCA-Unisinos)",
        "description": "Provisional local codes for the BrainPause wellness prototype (academic seminar). "
        "The canonical URL uses the reserved example.org domain and must be replaced before any use "
        "outside the seminar. Codes describe consumer wellness telemetry and model outputs; none of them "
        "denotes a diagnosis or a clinical finding.",
        "caseSensitive": True,
        "content": "complete",
        "count": len(LOCAL_CODES),
        "concept": [
            {"code": code, "display": display, "definition": _DEFINITIONS[code]}
            for code, display in LOCAL_CODES.items()
        ],
    }


def _quality(status: QualityGateResult, reasons=None) -> QualityEvaluation:
    return QualityEvaluation(status=status, reasons=reasons or [], contact_quality=0.0, imu_motion=0.1)


_SYNTHETIC_WINDOW = {
    "timestamp": "2026-11-30T21:00:05+00:00",
    "window_id": 5,
    "p_vigilance_drop": 0.62,
    "alpha_theta_ratio": 0.75,
    "raw_delta": 400.0,
    "raw_theta": 200.0,
    "raw_alpha": 150.0,
    "raw_beta": 250.0,
    "total_band_power": 1000.0,
    "vigilance_state_label": "vigilance-drop",
}


def build_examples() -> Dict[str, Dict[str, Any]]:
    """Returns {filename: resource dict} for every example resource."""
    no_alert = AlertDecisionResult(
        trigger_alert=False, reason="below persistence", sustained_seconds=5,
        alerts_in_last_hour=0, in_refractory=False, budget_exceeded=False,
    )
    examples: Dict[str, Any] = {}

    examples["Device-brainlink-01.json"] = build_fhir_device(
        device_id="brainlink-01",
        manufacturer="Macrotellect",
        model_name="BrainLink headband (single frontal channel, TGAM module)",
        source_type=SOURCE_DEVICE_LIVE,
    )
    examples["Observation-live-usable.json"] = build_fhir_observation(
        dict(_SYNTHETIC_WINDOW), _quality(QualityGateResult.USABLE), no_alert,
        user_id="P01", device_id="brainlink-01", source_type=SOURCE_DEVICE_LIVE,
    )
    examples["Observation-live-indeterminate.json"] = build_fhir_observation(
        dict(_SYNTHETIC_WINDOW, window_id=6, timestamp="2026-11-30T21:00:06+00:00"),
        _quality(QualityGateResult.INDETERMINATE, ["poor_signal 200 > 50 (no skin contact)"]), no_alert,
        user_id="P01", device_id="brainlink-01", source_type=SOURCE_DEVICE_LIVE,
    )
    examples["Observation-replay-quality-not-measured.json"] = build_fhir_observation(
        {
            "timestamp": "2026-11-30T21:10:00+00:00",
            "window_id": 12,
            "p_vigilance_drop": 0.18,
            "alpha_theta_ratio": 1.4,
            "vigilance_state_label": "vigilant",
        },
        _quality(QualityGateResult.USABLE), no_alert,
        user_id="P02", device_id="replay-export1hz", source_type=SOURCE_SESSION_REPLAY,
        quality_measured=False,
    )
    examples["Observation-simulated.json"] = build_fhir_observation(
        {
            "timestamp": "2026-11-30T21:20:00+00:00",
            "window_id": 45,
            "p_vigilance_drop": 0.91,
            "alpha_theta_ratio": 0.55,
            "raw_alpha": 8.1,
            "raw_theta": 14.7,
        },
        _quality(QualityGateResult.USABLE), no_alert,
        user_id="user-01", device_id="simulator-01", source_type=SOURCE_SIMULATED,
    )

    resources = {name: json.loads(observation_to_json(res)) for name, res in examples.items()}
    resources["Patient-P01.json"] = {
        "resourceType": "Patient",
        "id": "P01",
        "meta": json.loads(get_fhir_lgpd_security_meta().model_dump_json(exclude_none=True)),
        "text": {
            "status": "generated",
            "div": '<div xmlns="http://www.w3.org/1999/xhtml">Technical FHIR subject for the '
            "pseudonymised volunteer P01 of an academic wellness prototype. Not a clinical patient "
            "record; carries no name, contact or identifier.</div>",
        },
        "active": True,
    }
    return resources


def _dump(obj: Dict[str, Any]) -> str:
    return json.dumps(obj, indent=2, ensure_ascii=False) + "\n"


def expected_files() -> Dict[Path, str]:
    files = {FHIR_DIR / "CodeSystem-brainpause.json": _dump(build_codesystem())}
    for name, resource in build_examples().items():
        files[EXAMPLES_DIR / name] = _dump(resource)
    return files


def main() -> None:
    EXAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    for path, content in expected_files().items():
        path.write_text(content, encoding="utf-8")
        print(f"wrote {path.relative_to(ROOT)} (FHIR {FHIR_VERSION})")


if __name__ == "__main__":
    main()
