"""Storage & Interoperability Layer — FHIR R4 Observation & Device Generator.

WHY THIS MODULE EXISTS
----------------------
Each processed 1 Hz window becomes one HL7 FHIR ``Observation`` that any FHIR
consumer can parse. The resources are built with the R4B models of
``fhir.resources`` (``fhir.resources.R4B``): since ``fhir.resources`` 7.0.0
the root package is R5 and there is no separate R4 sub-package; the package
README states that R4B "is coming with not that much changes over the release
of R4". The elements used here (``status``, ``category``, ``code``,
``subject``, ``effectiveDateTime``, ``device``, ``method``, ``component``,
``dataAbsentReason``, ``meta``, ``note``; ``Device.deviceName``) exist with the
same shape in R4 (4.0.1) and R4B (4.3.0). Root-package (R5) models must NOT be
used: R5 renamed ``Device.deviceName`` to ``Device.name`` (``value`` instead
of ``name``), which does not validate as R4/R4B.

DESIGN RULES
------------
1. **No silent drops.** Windows rejected by the quality gate are still emitted
   (``status = preliminary``); their numeric components carry
   ``dataAbsentReason`` instead of a value (invariant obs-6:
   "dataAbsentReason SHALL only be present if Observation.value[x] is not
   present" — applied to every component as well).
2. **Quality not measured is not quality passed.** When the source never
   reported contact quality (e.g. an app export replayed without the
   POOR_SIGNAL column), the quality component carries
   ``dataAbsentReason = not-performed``.
3. **Provenance is mandatory.** Every Observation states whether it came from
   a live device, a replayed recorded session, or the synthetic generator, in
   two places: ``meta.tag`` (filterable with the ``_tag`` search parameter)
   and ``Observation.method``. Reason for the duplication: the FHIR spec says
   for ``Meta.tag`` that "applications are not required to consider the tags
   when interpreting the meaning of a resource", so the tag alone could be
   ignored; ``method`` ("Indicates the mechanism used to perform the
   observation") is part of the resource content. Synthetic windows also get
   the HL7 security label ``HTEST`` (test health data).
4. **Codes.** Local concepts use the BrainPause CodeSystem
   (``fhir/CodeSystem-brainpause.json``, provisional canonical URL below).
   LOINC is used only for relative band power (band / total power), where the
   LOINC meaning matches: 60850-5 delta, 60851-3 theta, 60848-9 alpha,
   60849-7 beta ("<band> frequency relative power on EEG", https://loinc.org/).
5. **Subject.** ``Patient/<pseudonym>`` is a technical FHIR subject reference
   for a pseudonymised volunteer, not a clinical patient record.
"""

import math
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from fhir.resources.R4B.annotation import Annotation
from fhir.resources.R4B.codeableconcept import CodeableConcept
from fhir.resources.R4B.coding import Coding
from fhir.resources.R4B.device import Device, DeviceDeviceName
from fhir.resources.R4B.meta import Meta
from fhir.resources.R4B.observation import Observation, ObservationComponent
from fhir.resources.R4B.quantity import Quantity
from fhir.resources.R4B.reference import Reference

from src.decision_layer import AlertDecisionResult
from src.privacy import (
    get_fhir_lgpd_security_meta,
    get_test_data_security_coding,
    pseudonymize_identifier,
)
from src.quality_gate import QualityEvaluation, QualityGateResult

FHIR_VERSION = "4.0.1"  # target release; validated with fhir.resources.R4B models

# HL7 terminology canonical URLs. (The previous version used the misspelled
# host "terminology.hlth.org", which no terminology server resolves.)
HL7_DATA_ABSENT_REASON_SYSTEM = "http://terminology.hl7.org/CodeSystem/data-absent-reason"
HL7_OBS_CATEGORY_SYSTEM = "http://terminology.hl7.org/CodeSystem/observation-category"
HL7_OBS_INTERPRETATION_SYSTEM = "http://terminology.hl7.org/CodeSystem/v3-ObservationInterpretation"
LOINC_SYSTEM = "http://loinc.org"
UCUM_SYSTEM = "http://unitsofmeasure.org"

# Provisional canonical URL of the project CodeSystem. example.org is reserved
# (RFC 2606), which makes the provisional status explicit. Replace before any
# use outside the seminar and keep fhir/CodeSystem-brainpause.json in sync.
LOCAL_CODE_SYSTEM = "https://brainpause.example.org/fhir/CodeSystem/brainpause"

# Acquisition provenance codes (also defined in the CodeSystem).
SOURCE_DEVICE_LIVE = "device-live"
SOURCE_SESSION_REPLAY = "session-replay"
SOURCE_SIMULATED = "simulated"
SOURCE_DISPLAY = {
    SOURCE_DEVICE_LIVE: "Live acquisition from the headband",
    SOURCE_SESSION_REPLAY: "Replay of a recorded session",
    SOURCE_SIMULATED: "Synthetic signal generator",
}
VALID_SOURCE_TYPES = tuple(SOURCE_DISPLAY)

# Relative band power: band key in the window -> (local code, LOINC code, LOINC display)
_RELATIVE_BANDS = {
    "raw_delta": ("relative-band-power-delta", "60850-5", "Delta frequency relative power on EEG"),
    "raw_theta": ("relative-band-power-theta", "60851-3", "Theta frequency relative power on EEG"),
    "raw_alpha": ("relative-band-power-alpha", "60848-9", "Alpha frequency relative power on EEG"),
    "raw_beta": ("relative-band-power-beta", "60849-7", "Beta frequency relative power on EEG"),
}
_ABSOLUTE_BANDS = {
    "raw_delta": ("band-power-delta", "Delta band power (source units)"),
    "raw_theta": ("band-power-theta", "Theta band power (source units)"),
    "raw_alpha": ("band-power-alpha", "Alpha band power (source units)"),
    "raw_beta": ("band-power-beta", "Beta band power (source units)"),
}

# Every local code emitted by this module (checked against the CodeSystem in tests).
LOCAL_CODES = {
    "vigilance-window": "Frontal signal vigilance window",
    "consumer-wellness-telemetry": "Consumer wellness telemetry",
    "p-vigilance-drop": "Model probability of vigilance drop",
    "alpha-theta-ratio": "Alpha to theta band power ratio",
    "quality-gate-status": "Signal quality gate status",
    "usable": "Usable",
    "indeterminate": "Indeterminate",
    "model-vigilance-state": "Model vigilance state",
    "vigilant": "Vigilant",
    "vigilance-drop": "Vigilance drop",
    "calibrating": "Session calibration",
    "alert-triggered": "Pause suggestion dispatched",
    **{code: display for code, display in _ABSOLUTE_BANDS.values()},
    **{code: display for code, _, display in _RELATIVE_BANDS.values()},
    **SOURCE_DISPLAY,
}


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def _local(code: str) -> Coding:
    return Coding(system=LOCAL_CODE_SYSTEM, code=code, display=LOCAL_CODES[code])


def _local_concept(code: str, text: Optional[str] = None) -> CodeableConcept:
    return CodeableConcept(coding=[_local(code)], text=text)


def _absent(code: str, text: Optional[str] = None) -> CodeableConcept:
    displays = {
        "error": "Error",
        "not-performed": "Not Performed",
        "not-a-number": "Not a Number (NaN)",
        "temp-unknown": "Temporarily Unknown",
    }
    return CodeableConcept(
        coding=[Coding(system=HL7_DATA_ABSENT_REASON_SYSTEM, code=code, display=displays[code])],
        text=text,
    )


def _ucum(value: float, code: str = "1", unit: Optional[str] = None) -> Quantity:
    return Quantity(value=value, unit=unit or code, system=UCUM_SYSTEM, code=code)


def _as_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _significant(value: float, digits: int = 6) -> float:
    return float(f"{value:.{digits}g}")


_REJECTED_TEXT = "Withheld: window rejected by the signal quality gate"


def _numeric_component(
    concept: CodeableConcept,
    value: Optional[float],
    is_usable: bool,
    quantity_factory,
) -> ObservationComponent:
    """Builds a numeric component honouring obs-6 (value XOR dataAbsentReason)."""
    if not is_usable:
        return ObservationComponent(code=concept, dataAbsentReason=_absent("error", _REJECTED_TEXT))
    if value is None:
        return ObservationComponent(
            code=concept, dataAbsentReason=_absent("not-performed", "Value not provided by the pipeline")
        )
    if not math.isfinite(value):
        return ObservationComponent(code=concept, dataAbsentReason=_absent("not-a-number"))
    return ObservationComponent(code=concept, valueQuantity=quantity_factory(value))


def resolve_source_type(window: Dict[str, Any], source_type: Optional[str] = None) -> str:
    """Resolves the acquisition provenance of a window.

    Order: explicit argument > ``window["source_type"]`` > heuristic. The
    heuristic never claims a live device: a window that carries replay-session
    identifiers (``session_id`` / ``participant_id``) is ``session-replay``;
    anything else is ``simulated``. Live sources must pass ``device-live``
    explicitly.
    """
    candidate = source_type or window.get("source_type")
    if candidate is not None:
        if candidate not in VALID_SOURCE_TYPES:
            raise ValueError(f"source_type must be one of {VALID_SOURCE_TYPES}, got {candidate!r}")
        return candidate
    if "session_id" in window or "participant_id" in window:
        return SOURCE_SESSION_REPLAY
    return SOURCE_SIMULATED


def _resolve_quality_measured(
    window: Dict[str, Any], quality_eval: QualityEvaluation, quality_measured: Optional[bool]
) -> bool:
    for candidate in (quality_measured, window.get("quality_measured"), getattr(quality_eval, "quality_measured", None)):
        if candidate is not None:
            return bool(candidate)
    return True  # backward-compatible default: the gate evaluated real fields


def _provenance_meta(source: str) -> Meta:
    meta = get_fhir_lgpd_security_meta()
    security = list(meta.security or [])
    if source == SOURCE_SIMULATED:
        security.append(get_test_data_security_coding())
    return Meta(security=security, tag=[_local(source)])


# ---------------------------------------------------------------------------
# Device
# ---------------------------------------------------------------------------
def build_fhir_device(
    device_id: str = "tgam-headband-01",
    manufacturer: str = "NeuroSky",
    model_name: str = "TGAM Single-Channel EEG",
    source_type: Optional[str] = None,
) -> Device:
    """Builds an R4/R4B ``Device`` for the signal source of the session.

    Args:
        device_id: FHIR logical id (``[A-Za-z0-9-.]{1,64}``).
        manufacturer: Hardware manufacturer name.
        model_name: Human-friendly model name (``deviceName.type =
            user-friendly-name``).
        source_type: Optional provenance code (``device-live``,
            ``session-replay``, ``simulated``). When given, it is added as
            ``meta.tag`` and ``Device.type`` so a replay or simulator session is
            not presented as live hardware.

    Returns:
        A FHIR R4B ``Device`` instance.
    """
    kwargs: Dict[str, Any] = {}
    if source_type is not None:
        if source_type not in VALID_SOURCE_TYPES:
            raise ValueError(f"source_type must be one of {VALID_SOURCE_TYPES}, got {source_type!r}")
        kwargs["meta"] = _provenance_meta(source_type)
        kwargs["type"] = _local_concept(source_type)
    else:
        kwargs["meta"] = get_fhir_lgpd_security_meta()
    return Device(
        id=device_id,
        status="active",
        manufacturer=manufacturer,
        deviceName=[DeviceDeviceName(name=model_name, type="user-friendly-name")],
        **kwargs,
    )


# ---------------------------------------------------------------------------
# Observation
# ---------------------------------------------------------------------------
def build_fhir_observation(
    window: Dict[str, Any],
    quality_eval: QualityEvaluation,
    decision_result: Optional[AlertDecisionResult] = None,
    user_id: str = "user-01",
    device_id: str = "tgam-headband-01",
    source_type: Optional[str] = None,
    quality_measured: Optional[bool] = None,
) -> Observation:
    """Converts one processed window into an R4/R4B ``Observation``.

    Args:
        window: Telemetry dictionary from the acquisition layer (optionally
            with ``raw_delta``/``raw_theta``/``raw_alpha``/``raw_beta`` and
            ``total_band_power``; ``source_type`` and ``quality_measured``
            may also be carried here).
        quality_eval: Quality gate result.
        decision_result: Optional decision-layer result.
        user_id: Subject identifier. Pseudonymised again here (idempotent for
            opaque IDs such as ``P01``) as defence in depth.
        device_id: Logical id of the ``Device`` resource.
        source_type: ``device-live`` | ``session-replay`` | ``simulated``.
            Optional; see :func:`resolve_source_type` for the safe default.
        quality_measured: False when the source did not report contact
            quality (e.g. app export without POOR_SIGNAL). Optional; default
            True (previous behaviour).

    Returns:
        A FHIR R4B ``Observation`` instance.
    """
    subject_id = pseudonymize_identifier(user_id)
    source = resolve_source_type(window, source_type)
    measured = _resolve_quality_measured(window, quality_eval, quality_measured)
    is_usable = quality_eval.status == QualityGateResult.USABLE
    timestamp_str = window.get("timestamp") or datetime.now(timezone.utc).isoformat()
    window_idx = window.get("window_id", 0)

    components: List[ObservationComponent] = []

    # 1. Model probability of vigilance drop (dimensionless, [0, 1]).
    p_drop = _as_float(window.get("p_vigilance_drop"))
    if is_usable and window.get("vigilance_state_label") == "calibrating":
        # First windows of a session build the per-session baseline: no
        # probability exists yet, so none is reported (never a placeholder 0.0).
        components.append(
            ObservationComponent(
                code=_local_concept("p-vigilance-drop"),
                dataAbsentReason=_absent("temp-unknown", "Session calibration (baseline windows)"),
            )
        )
    else:
        components.append(
            _numeric_component(
                _local_concept("p-vigilance-drop"),
                None if p_drop is None else round(p_drop, 4),
                is_usable,
                lambda v: _ucum(v),
            )
        )

    # 2. Alpha/theta ratio (dimensionless).
    at_ratio = _as_float(window.get("alpha_theta_ratio"))
    components.append(
        _numeric_component(
            _local_concept("alpha-theta-ratio"),
            None if at_ratio is None else _significant(at_ratio, 4),
            is_usable,
            lambda v: _ucum(v),
        )
    )

    # 3. Absolute band powers, device/pipeline units -> UCUM arbitrary unit.
    bands = {key: _as_float(window.get(key)) for key in _ABSOLUTE_BANDS if key in window}
    for key, value in bands.items():
        code, _ = _ABSOLUTE_BANDS[key]
        components.append(
            _numeric_component(
                _local_concept(code),
                None if value is None else _significant(value),
                is_usable,
                lambda v: _ucum(v, code="[arb'U]", unit="arbitrary unit"),
            )
        )

    # 4. Relative band powers (band / total), the only place LOINC applies.
    total = _as_float(window.get("total_band_power"))
    if total is None and len(bands) == 4 and all(v is not None for v in bands.values()):
        total = sum(bands.values())
    if total is not None and math.isfinite(total) and total > 0:
        for key, value in bands.items():
            local_code, loinc_code, loinc_display = _RELATIVE_BANDS[key]
            concept = CodeableConcept(
                coding=[
                    _local(local_code),
                    Coding(system=LOINC_SYSTEM, code=loinc_code, display=loinc_display),
                ]
            )
            relative = None if value is None else round(value / total, 6)
            components.append(_numeric_component(concept, relative, is_usable, lambda v: _ucum(v)))

    # 5. Signal quality gate status.
    if not measured and is_usable:
        components.append(
            ObservationComponent(
                code=_local_concept("quality-gate-status"),
                dataAbsentReason=_absent(
                    "not-performed",
                    "Signal quality not reported by the source (e.g. export without POOR_SIGNAL)",
                ),
            )
        )
    elif is_usable:
        components.append(
            ObservationComponent(
                code=_local_concept("quality-gate-status"),
                valueCodeableConcept=_local_concept("usable", text="usable"),
            )
        )
    else:
        # Measured and failed: this IS a value, so no dataAbsentReason (obs-6).
        # text "IND" kept for the subscriber/dashboard parsers.
        components.append(
            ObservationComponent(
                code=_local_concept("quality-gate-status"),
                valueCodeableConcept=_local_concept("indeterminate", text="IND"),
                interpretation=[
                    CodeableConcept(
                        coding=[Coding(system=HL7_OBS_INTERPRETATION_SYSTEM, code="IND", display="Indeterminate")]
                    )
                ],
            )
        )

    # 6. Qualitative model state, only when inference ran on a usable window.
    model_state = window.get("vigilance_state_label")
    if is_usable and model_state in ("vigilant", "vigilance-drop", "calibrating"):
        components.append(
            ObservationComponent(
                code=_local_concept("model-vigilance-state"),
                valueCodeableConcept=_local_concept(model_state, text=LOCAL_CODES[model_state]),
            )
        )

    # 7. Decision layer output.
    trigger_alert = decision_result.trigger_alert if decision_result else False
    components.append(
        ObservationComponent(code=_local_concept("alert-triggered"), valueBoolean=bool(trigger_alert))
    )

    notes = None
    if not is_usable and quality_eval.reasons:
        notes = [Annotation(text="Quality gate: " + "; ".join(str(r) for r in quality_eval.reasons))]

    return Observation(
        id=f"obs-{subject_id}-w{window_idx}",
        meta=_provenance_meta(source),
        status="preliminary",
        category=[
            CodeableConcept(
                coding=[Coding(system=HL7_OBS_CATEGORY_SYSTEM, code="activity", display="Activity")]
            ),
            _local_concept("consumer-wellness-telemetry"),
        ],
        code=_local_concept("vigilance-window"),
        subject=Reference(reference=f"Patient/{subject_id}"),
        effectiveDateTime=timestamp_str,
        device=Reference(reference=f"Device/{device_id}"),
        method=_local_concept(source),
        component=components,
        note=notes,
    )


def observation_to_json(observation: Observation) -> str:
    """Serialises a FHIR resource to compact JSON (``exclude_none=True``)."""
    return observation.model_dump_json(exclude_none=True)
