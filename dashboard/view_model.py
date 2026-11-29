"""Presentation helpers for the BrainPause dashboard (no Streamlit imports).

Everything here is a pure function so it can be unit-tested without a
browser.  ``app_streamlit.py`` renders what these functions return.

DATA-ORIGIN CONTRACT (proposed to the FHIR owner, see ``ORIGIN_TAG_SYSTEM``)
-------------------------------------------------------------------------
The dashboard must always say where the numbers come from.  It looks for the
origin in the received Observation first and falls back to the gateway
configuration only when the payload does not carry it:

1. ``Observation.meta.tag`` coding with ``system = ORIGIN_TAG_SYSTEM`` and
   ``code`` in ``{"live", "replay", "simulated"}``  (preferred; ``meta.tag``
   is the FHIR R4 element for workflow/processing tags).
2. A component coded ``data-origin`` (``valueCodeableConcept`` or
   ``valueString``) with the same codes.
3. A top-level ``mode`` key (MQTT state payloads: ``live|replay|blind``).
4. Config fallback: ``source.type|kind|mode`` in ``config.yaml`` if present,
   else ``simulator.input_file`` set → replay, unset → simulated.

Signal quality is reported as *measured* only when the payload says so:
``meta.tag`` coding with ``system = QUALITY_TAG_SYSTEM`` and code
``measured`` / ``not-measured``, or a component ``signal-quality-measured``
with ``valueBoolean``.  Without that statement the dashboard shows
"not measured": the recorded COG-BCI replay carries zeroed quality columns,
so a passing quality gate there means "nothing was checked", not "good".
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any, Dict, Mapping, Optional

logger = logging.getLogger("BrainPauseDashboard")

ORIGIN_TAG_SYSTEM = "http://local-eeg-system/data-origin"
QUALITY_TAG_SYSTEM = "http://local-eeg-system/signal-quality"
# Provenance tag written by src/fhir_builder.py (meta.tag, codes device-live |
# session-replay | simulated).
BRAINPAUSE_CODE_SYSTEM = "https://brainpause.example.org/fhir/CodeSystem/brainpause"

ORIGIN_LIVE = "live"
ORIGIN_REPLAY = "replay"
ORIGIN_SIMULATED = "simulated"
ORIGIN_UNKNOWN = "unknown"

ORIGIN_LABELS = {
    ORIGIN_LIVE: "LIVE DEVICE",
    ORIGIN_REPLAY: "REPLAY OF RECORDED SESSION",
    ORIGIN_SIMULATED: "SIMULATED SIGNAL",
    ORIGIN_UNKNOWN: "DATA ORIGIN UNKNOWN",
}

# Background / foreground colours of the origin band (WCAG AA contrast).
ORIGIN_COLOURS = {
    ORIGIN_LIVE: ("#1b5e20", "#ffffff"),
    ORIGIN_REPLAY: ("#ffb300", "#1a1a1a"),
    ORIGIN_SIMULATED: ("#4a148c", "#ffffff"),
    ORIGIN_UNKNOWN: ("#424242", "#ffffff"),
}

# State shown when the window arrived but the pause model cannot score it
# (e.g. live headband: single frontal channel, model trained on COG-BCI).
STATE_NO_MODEL = "Signal received (no pause model)"
_MODEL_NOT_APPLICABLE_MARK = "not applicable"

MODEL_DISCLAIMER = "Model not validated — research prototype. Wellness use only; not a medical device."

_ALIASES = {
    "live": ORIGIN_LIVE, "live-device": ORIGIN_LIVE, "device": ORIGIN_LIVE,
    "thinkgear": ORIGIN_LIVE, "serial": ORIGIN_LIVE, "bluetooth": ORIGIN_LIVE,
    "brainlink": ORIGIN_LIVE,
    "replay": ORIGIN_REPLAY, "replay-recorded": ORIGIN_REPLAY, "recorded": ORIGIN_REPLAY,
    "file": ORIGIN_REPLAY, "csv": ORIGIN_REPLAY,
    "simulated": ORIGIN_SIMULATED, "simulation": ORIGIN_SIMULATED,
    "synthetic": ORIGIN_SIMULATED, "mock": ORIGIN_SIMULATED, "simulator": ORIGIN_SIMULATED,
}


def normalise_origin(value: Any) -> Optional[str]:
    """Maps a free-form origin/mode string to one of the ORIGIN_* codes."""
    if value is None:
        return None
    key = str(value).strip().lower()
    if key in _ALIASES:
        return _ALIASES[key]
    for alias, code in _ALIASES.items():
        if alias in key:
            return code
    return None


def _tag_code(payload: Mapping[str, Any], system: str) -> Optional[str]:
    for tag in (payload.get("meta") or {}).get("tag") or []:
        if isinstance(tag, Mapping) and tag.get("system") == system and tag.get("code"):
            return str(tag["code"])
    return None


def _component(payload: Mapping[str, Any], code: str) -> Optional[Mapping[str, Any]]:
    for comp in payload.get("component") or []:
        for coding in (comp.get("code") or {}).get("coding") or []:
            if coding.get("code") == code:
                return comp
    return None


def origin_from_payload(payload: Mapping[str, Any]) -> Optional[str]:
    """Returns the data origin declared by the message itself, if any."""
    code = normalise_origin(
        _tag_code(payload, ORIGIN_TAG_SYSTEM) or _tag_code(payload, BRAINPAUSE_CODE_SYSTEM)
    )
    if code:
        return code
    comp = _component(payload, "data-origin")
    if comp is not None:
        concept = comp.get("valueCodeableConcept") or {}
        raw = (concept.get("coding") or [{}])[0].get("code") or concept.get("text") or comp.get("valueString")
        code = normalise_origin(raw)
        if code:
            return code
    mode = payload.get("mode")
    if mode == "blind":
        return ORIGIN_LIVE  # blind validation runs on a live device with alerts hidden
    return normalise_origin(mode)


def origin_from_config(raw_config: Mapping[str, Any]) -> str:
    """Fallback origin from the gateway YAML (raw dict, so unknown sections survive)."""
    source = raw_config.get("source") or {}
    if isinstance(source, Mapping):
        for key in ("type", "kind", "mode", "name"):
            code = normalise_origin(source.get(key))
            if code:
                return code
    simulator = raw_config.get("simulator") or {}
    if isinstance(simulator, Mapping) and simulator.get("input_file"):
        return ORIGIN_REPLAY
    return ORIGIN_SIMULATED


def quality_measured_from_payload(payload: Mapping[str, Any]) -> Optional[bool]:
    """True/False if the message states whether signal quality was measured."""
    code = _tag_code(payload, QUALITY_TAG_SYSTEM)
    if code in ("measured", "not-measured"):
        return code == "measured"
    comp = _component(payload, "signal-quality-measured")
    if comp is not None and isinstance(comp.get("valueBoolean"), bool):
        return comp["valueBoolean"]
    # fhir_builder: quality-gate-status with dataAbsentReason "not-performed"
    # means the source does not report signal quality.
    comp = _component(payload, "quality-gate-status")
    if comp is not None:
        absent = ((comp.get("dataAbsentReason") or {}).get("coding") or [{}])[0].get("code")
        if absent == "not-performed":
            return False
        # Only messages from the current builder (which writes not-performed
        # when quality was not measured) can assert "measured"; legacy payloads
        # stay "not measured" unless they say otherwise.
        if "valueCodeableConcept" in comp and _tag_code(payload, BRAINPAUSE_CODE_SYSTEM):
            return True
    return None


def resolve_origin(latest: Optional[Mapping[str, Any]], raw_config: Mapping[str, Any]) -> Dict[str, Any]:
    """Origin shown in the band: from the latest message, else from config."""
    from_payload = (latest or {}).get("data_origin")
    if from_payload:
        code, how = from_payload, "declared by the received message"
    else:
        code = origin_from_config(raw_config)
        how = "from gateway config (message carries no origin tag)"
    bg, fg = ORIGIN_COLOURS.get(code, ORIGIN_COLOURS[ORIGIN_UNKNOWN])
    return {"code": code, "label": ORIGIN_LABELS.get(code, ORIGIN_LABELS[ORIGIN_UNKNOWN]),
            "source": how, "bg": bg, "fg": fg}


def signal_quality_indicator(latest: Optional[Mapping[str, Any]]) -> Dict[str, str]:
    """Signal-quality chip: level ∈ {not-measured, ok, poor, waiting}."""
    if not latest:
        return {"level": "waiting", "label": "Waiting for signal", "colour": "#757575",
                "detail": "No window received yet."}
    if latest.get("model_applicable") is False and not latest.get("signal_problem"):
        return {"level": "no-model", "label": "Signal received — no pause model for this source",
                "colour": "#37474f",
                "detail": "Contact check passed; the current model was trained on another sensor, "
                          "so no pause is suggested from this signal."}
    if latest.get("quality_measured") is not True:
        return {"level": "not-measured", "label": "Signal quality: not measured", "colour": "#616161",
                "detail": "This source does not report contact/motion quality; "
                          "the quality gate cannot reject windows."}
    if latest.get("is_usable", True):
        return {"level": "ok", "label": "Signal quality: good", "colour": "#2e7d32",
                "detail": "Contact and motion within limits for this window."}
    return {"level": "poor", "label": "Signal quality: poor — adjust headband", "colour": "#ef6c00",
            "detail": "Window not used for the pause suggestion."}


def parse_fhir_observation(payload_str: str, drop_threshold: float = 0.70) -> Dict[str, Any]:
    """Parses an incoming FHIR R4 Observation JSON into qualitative display fields.

    Absolute probabilities are not surfaced on screen; they only decide the
    qualitative state ("Steady" / "Lower vigilance" / "No reliable signal").
    """
    try:
        data = json.loads(payload_str)
        if not isinstance(data, dict):
            return {}
        effective_time = data.get("effectiveDateTime", datetime.now(timezone.utc).isoformat())
        subject = (data.get("subject") or {}).get("reference", "unknown").split("/")[-1]

        is_usable = True
        quality_code = "usable"
        alert_triggered = False
        p_drop_val: Optional[float] = None
        model_state: Optional[str] = None

        for comp in data.get("component") or []:
            for c in (comp.get("code") or {}).get("coding") or []:
                code_name = c.get("code")
                if code_name == "quality-gate-status":
                    concept = comp.get("valueCodeableConcept") or {}
                    val_cc = (concept.get("coding") or [{}])[0].get("code")
                    quality_code = val_cc or concept.get("text") or comp.get("valueString") or "usable"
                    absent = ((comp.get("dataAbsentReason") or {}).get("coding") or [{}])[0].get("code")
                    # "not-performed" = quality not measured by the source; the
                    # window is unverified, not rejected.
                    if str(quality_code).upper() in ("IND", "INDETERMINATE") or (
                        "dataAbsentReason" in comp and absent != "not-performed"
                    ):
                        is_usable = False
                elif code_name == "alert-triggered":
                    alert_triggered = bool(comp.get("valueBoolean", False))
                elif code_name == "p-vigilance-drop":
                    val_qty = (comp.get("valueQuantity") or {}).get("value")
                    if val_qty is not None:
                        p_drop_val = float(val_qty)
                    absent_p = ((comp.get("dataAbsentReason") or {}).get("coding") or [{}])[0].get("code")
                    # temp-unknown = session calibration: the window is fine,
                    # the model simply has no baseline yet.
                    if "dataAbsentReason" in comp and absent_p != "temp-unknown":
                        is_usable = False
                elif code_name == "model-vigilance-state":
                    model_state = ((comp.get("valueCodeableConcept") or {}).get("coding") or [{}])[0].get("code")

        # Split the gate's reasons: "model not applicable" is not a signal problem.
        reasons = []
        for note in data.get("note") or []:
            text = str((note or {}).get("text") or "")
            if text.startswith("Quality gate:"):
                text = text[len("Quality gate:"):]
            reasons += [r.strip() for r in text.split(";") if r.strip()]
        model_applicable = not any(_MODEL_NOT_APPLICABLE_MARK in r for r in reasons)
        signal_problem = any(_MODEL_NOT_APPLICABLE_MARK not in r for r in reasons)

        if not is_usable and not model_applicable and not signal_problem:
            state = STATE_NO_MODEL
        elif not is_usable:
            state = "No reliable signal"
        elif model_state == "calibrating":
            state = "Calibrating"
        elif alert_triggered or model_state == "vigilance-drop" or (
            model_state is None and p_drop_val is not None and p_drop_val >= drop_threshold
        ):
            state = "Lower vigilance"
        else:
            state = "Steady"

        return {
            "timestamp": effective_time,
            "user_id": subject,
            "quality_status": "IND" if not is_usable else "USABLE",
            "is_usable": is_usable,
            "vigilance_state": state,
            "alert_triggered": alert_triggered,
            "data_origin": origin_from_payload(data),
            "quality_measured": quality_measured_from_payload(data),
            "model_applicable": model_applicable,
            "signal_problem": signal_problem,
            "raw": data,
        }
    except Exception as e:  # malformed message must never break the UI
        logger.error(f"Error parsing FHIR observation payload: {e}")
        return {}


def inspector_view(raw: Mapping[str, Any]) -> Dict[str, Any]:
    """Copy of the Observation for on-screen inspection with the subject hidden.

    The FHIR subject is a technical pseudonymous reference and is not shown
    on screen (privacy rule of the presentation layer).
    """
    view = json.loads(json.dumps(raw))
    if "subject" in view:
        view["subject"] = {"display": "(pseudonymous subject — hidden on screen)"}
    return view
