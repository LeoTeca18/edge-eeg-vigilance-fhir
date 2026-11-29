"""Edge Gateway Layer — Signal Quality Assessment (Quality Gate).

WHY THIS MODULE EXISTS
----------------------
Single-channel consumer EEG headbands (e.g. NeuroSky TGAM) are highly
susceptible to two physical artifact categories:

    1. **Poor electrode contact**: When the forehead sensor lifts or the user
       sweats excessively, impedance rises and the frontal signal becomes noise.
    2. **Excessive motion**: Head movements, jaw clenching, or walking
       introduce EMG and accelerometer artifacts that corrupt spectral features.

If these corrupted windows were fed directly to the decision engine, the
vigilance-drop probability would be meaningless — leading to either false
alerts (alarm fatigue) or missed events.

This module acts as a **binary quality gate**: each window is classified as
either ``USABLE`` (passed every check that could be run) or ``INDETERMINATE``
(failed one or more).

IMPORTANT DESIGN DECISION — NO DATA IS DROPPED
-----------------------------------------------
Indeterminate windows are **never** discarded silently.  Instead, the gate
returns detailed rejection reasons so that the FHIR builder can encode them
with ``status="preliminary"``, ``valueString="indeterminate"``, and a
``dataAbsentReason`` of ``"unreliable"``.

IMPORTANT DESIGN DECISION — "NOT MEASURED" IS NOT "OK"
------------------------------------------------------
A quality field that the source never measured (column absent, value
``None``/NaN, or the placeholder signature of a derived CSV where every
quality field is exactly 0) is reported as *not measured*.  It is not
checked (there is nothing to check), and the evaluation carries
``provenance`` = ``measured`` | ``partial`` | ``not_measured`` plus the list
of unmeasured fields.  ``quality_label`` is ``"ok"`` only when the window
passed AND every quality field was measured.

``unmeasured_policy`` decides what happens to the window status:

* ``"pass_unverified"`` (default): status follows the checks that could run;
  the window stays usable but is labelled ``not_measured`` / ``partial``.
  Keeps the replay demo working while being explicit that the gate was not
  exercised.
* ``"reject"``: a window whose electrode contact was not measured is
  ``INDETERMINATE``.

RAW SIGNAL PATH
---------------
When the window carries ``raw_counts`` (raw ThinkGear samples), the gate also
runs ``src.raw_quality.assess_raw_window`` on it (with ``poor_signal_values``
and ``esense`` when present) and merges the result: raw-derived blink and EMG
checks count as measured, and contact counts as measured only when POOR_SIGNAL
values were received.

HOW IT WORKS
------------
``QualityGate.evaluate_window(window)`` resolves which quality fields were
measured, compares each measured field against configurable thresholds (from
``QualityConfig``), optionally runs the raw detector, collects human-readable
rejection reasons, and returns a ``QualityEvaluation`` Pydantic model.
"""

import math
from enum import Enum
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set

from pydantic import BaseModel, Field
from src.config_loader import QualityConfig

QUALITY_FIELDS = ("contact_quality", "imu_motion", "blink_count", "emg_power")
UNMEASURED_POLICIES = ("pass_unverified", "reject")


class QualityGateResult(str, Enum):
    """Signal quality outcome enumeration.

    Only two states are possible — there is no partial pass.  A window is
    either trustworthy for inference as far as it could be checked
    (``USABLE``) or it carries one or more physical artifacts that make the
    signal unreliable (``INDETERMINATE``).  Whether the checks could actually
    run is reported separately in ``QualityEvaluation.provenance``.
    """
    USABLE = "usable"
    INDETERMINATE = "indeterminate"


class QualityProvenance(str, Enum):
    """Whether the quality fields of a window came from a real measurement."""
    MEASURED = "measured"
    PARTIAL = "partial"
    NOT_MEASURED = "not_measured"


class QualityEvaluation(BaseModel):
    """Structured result returned after evaluating a single window.

    This model is consumed by:
    - ``AlertDecisionEngine.process_window()`` → uses ``is_usable``.
    - ``build_fhir_observation()`` → uses ``status`` and ``reasons``; should
      also use ``provenance`` / ``quality_label`` (see the a02 report).

    New fields (``provenance`` …) have defaults, so existing constructors
    keep working.
    """
    status: QualityGateResult
    reasons: List[str] = Field(
        default_factory=list,
        description=(
            "Human-readable list of rejection reasons.  Empty when the window "
            "is usable; populated with one entry per failed threshold check "
            "when indeterminate."
        ),
    )
    contact_quality: float
    imu_motion: float
    provenance: QualityProvenance = Field(
        default=QualityProvenance.MEASURED,
        description="measured | partial | not_measured (quality fields of the source).",
    )
    measured_fields: List[str] = Field(default_factory=list)
    unmeasured_fields: List[str] = Field(default_factory=list)
    notes: List[str] = Field(
        default_factory=list,
        description="Non-rejecting remarks, e.g. which fields were not measured and why.",
    )
    raw_quality: Optional[Dict[str, Any]] = Field(
        default=None, description="Output of src.raw_quality.assess_raw_window when raw samples were present."
    )

    @property
    def is_usable(self) -> bool:
        """``True`` when the window passed every check that could run."""
        return self.status == QualityGateResult.USABLE

    @property
    def is_verified(self) -> bool:
        """``True`` only when every quality field was actually measured."""
        return self.provenance == QualityProvenance.MEASURED

    @property
    def quality_label(self) -> str:
        """``ok`` | ``not_measured`` | ``partially_measured`` | ``rejected``."""
        if not self.is_usable:
            return "rejected"
        if self.provenance == QualityProvenance.NOT_MEASURED:
            return "not_measured"
        if self.provenance == QualityProvenance.PARTIAL:
            return "partially_measured"
        return "ok"


# ---------------------------------------------------------------------------
# Provenance helpers
# ---------------------------------------------------------------------------

def _as_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def is_placeholder_quality(values: Mapping[str, Any]) -> bool:
    """Placeholder signature of a derived CSV: every quality field present and
    exactly 0.

    Rationale: ``contact_quality == 0`` (TGAM perfect contact) and
    ``blink_count == 0`` are plausible alone, but an IMU motion index and an
    EMG power that are both exactly 0.0 are not physical measurements.
    INFERENCE (confidence high) for the joint rule.
    """
    vals = [_as_float(values.get(f)) for f in QUALITY_FIELDS]
    return all(v is not None and v == 0.0 for v in vals)


def audit_quality_columns(data: Any) -> Dict[str, str]:
    """Classifies each quality column of a replay source.

    Args:
        data: a ``pandas.DataFrame`` or an iterable of row mappings.

    Returns:
        ``{field: "absent" | "all_missing" | "constant" | "varying"}``.
    """
    try:
        import pandas as pd  # noqa: WPS433 (optional at runtime)
        if isinstance(data, pd.DataFrame):
            out: Dict[str, str] = {}
            for f in QUALITY_FIELDS:
                if f not in data.columns:
                    out[f] = "absent"
                    continue
                col = pd.to_numeric(data[f], errors="coerce").dropna()
                if col.empty:
                    out[f] = "all_missing"
                elif col.nunique() == 1:
                    out[f] = "constant"
                else:
                    out[f] = "varying"
            return out
    except ImportError:  # pragma: no cover
        pass
    rows = list(data)
    out = {}
    for f in QUALITY_FIELDS:
        present = [r for r in rows if f in r]
        if not present:
            out[f] = "absent"
            continue
        vals = {v for v in (_as_float(r.get(f)) for r in present) if v is not None}
        out[f] = "all_missing" if not vals else ("constant" if len(vals) == 1 else "varying")
    return out


def unmeasured_from_audit(audit: Mapping[str, str]) -> Set[str]:
    """Fields to treat as not measured for a whole replay source.

    * absent / all missing → not measured.
    * constant ``imu_motion``, ``emg_power`` or ``blink_count`` → not measured
      (a continuous physical index, or the blink count of a person over a
      whole recording, cannot be constant; INFERENCE, confidence high).
    * constant ``contact_quality`` alone is plausible (perfect contact all
      session); it is treated as not measured only when the three other
      fields are also not measured.
    """
    out = {f for f, s in audit.items() if s in ("absent", "all_missing")}
    for f in ("imu_motion", "emg_power", "blink_count"):
        if audit.get(f) == "constant":
            out.add(f)
    if audit.get("contact_quality") == "constant" and {"imu_motion", "emg_power", "blink_count"} <= out:
        out.add("contact_quality")
    return out


class QualityGate:
    """Evaluates window usability based on electrode contact, inertial
    motion, blink and EMG artifacts — only on the fields that were measured.

    The gate is intentionally simple (threshold comparisons) because it runs
    on every single window at 1 Hz and must be deterministic, fast, and easy
    to audit.
    """

    def __init__(
        self,
        config: Optional[QualityConfig] = None,
        unmeasured_fields: Optional[Iterable[str]] = None,
        unmeasured_policy: Optional[str] = None,
        raw_config: Any = None,
    ):
        """Initialises the quality gate.

        Args:
            config: ``QualityConfig`` thresholds (Pydantic defaults if ``None``).
            unmeasured_fields: quality fields known to be not measured for the
                whole source (e.g. from ``unmeasured_from_audit`` on the replay
                CSV at start-up).  Optional.
            unmeasured_policy: ``"pass_unverified"`` (default) or ``"reject"``.
                If ``None``, read from ``config.unmeasured_policy`` when that
                field exists, otherwise the default.
            raw_config: optional ``src.raw_quality.RawQualityConfig`` for the
                raw-signal path.
        """
        self.config = config or QualityConfig()
        self.unmeasured_fields: Set[str] = set(unmeasured_fields or ())
        unknown = self.unmeasured_fields - set(QUALITY_FIELDS)
        if unknown:
            raise ValueError(f"Unknown quality fields: {sorted(unknown)}")
        policy = unmeasured_policy or getattr(self.config, "unmeasured_policy", None) or "pass_unverified"
        if policy not in UNMEASURED_POLICIES:
            raise ValueError(f"unmeasured_policy must be one of {UNMEASURED_POLICIES}, got {policy!r}")
        self.unmeasured_policy = policy
        self.raw_config = raw_config

    # ------------------------------------------------------------------
    def _resolve_unmeasured(self, window: Mapping[str, Any]) -> Set[str]:
        explicit_measured = window.get("quality_fields_measured")
        if explicit_measured is not None:
            return set(QUALITY_FIELDS) - set(explicit_measured)
        if str(window.get("quality_provenance", "")).lower() in ("not_measured", "not measured"):
            return set(QUALITY_FIELDS)
        out = set(self.unmeasured_fields)
        for f in QUALITY_FIELDS:
            if _as_float(window.get(f)) is None:
                out.add(f)
        if is_placeholder_quality(window):
            out |= set(QUALITY_FIELDS)
        return out

    def evaluate_window(self, window: Dict[str, Any]) -> QualityEvaluation:
        """Runs contact quality, motion, blink, and EMG artifact checks on a
        single window, on the fields that were measured.

        All checks always run (no short-circuit) and all failing reasons are
        collected.

        Args:
            window: Dictionary with any of ``contact_quality``,
                ``imu_motion``, ``blink_count``, ``emg_power``; optionally
                ``raw_counts`` (+ ``fs_hz``, ``poor_signal_values``,
                ``esense``) for the raw path, ``quality_fields_measured``
                (list) or ``quality_provenance`` from the acquisition source.

        Returns:
            ``QualityEvaluation`` with status, reasons, provenance and the
            metric values (NaN for unmeasured contact/motion).
        """
        unmeasured = self._resolve_unmeasured(window)
        reasons: List[str] = []
        notes: List[str] = []

        contact = _as_float(window.get("contact_quality"))
        motion = _as_float(window.get("imu_motion"))
        blink_count = _as_float(window.get("blink_count"))
        emg_power = _as_float(window.get("emg_power"))

        # Check 1: Electrode contact (TGAM reports 0 for perfect contact)
        if "contact_quality" not in unmeasured and contact > self.config.contact_quality_max_threshold:
            reasons.append(
                f"Poor electrode contact quality ({contact:.1f} > threshold "
                f"{self.config.contact_quality_max_threshold:.1f})"
            )

        # Check 2: Inertial motion artifact
        if "imu_motion" not in unmeasured and motion > self.config.imu_motion_max_threshold:
            reasons.append(
                f"Excessive head/body movement index ({motion:.2f} > threshold "
                f"{self.config.imu_motion_max_threshold:.2f})"
            )

        # Check 3: Excessive blink artifacts (EOG contamination of Fp1)
        if "blink_count" not in unmeasured and int(blink_count) > self.config.blink_count_max_threshold:
            reasons.append(
                f"Excessive blink count ({int(blink_count)} > threshold "
                f"{self.config.blink_count_max_threshold})"
            )

        # Check 4: High-beta / EMG proxy power (muscle artifact)
        if "emg_power" not in unmeasured and emg_power > self.config.emg_power_max_threshold:
            reasons.append(
                f"High EMG/beta proxy power ({emg_power:.1f} > threshold "
                f"{self.config.emg_power_max_threshold:.1f})"
            )

        # Raw path: compute quality from the raw samples themselves.
        raw_result = None
        if window.get("raw_counts") is not None:
            from src.raw_quality import assess_raw_window  # local import keeps legacy path light

            raw_result = assess_raw_window(
                window["raw_counts"],
                fs_hz=float(window.get("fs_hz", 512.0)),
                poor_signal=window.get("poor_signal_values"),
                esense=window.get("esense"),
                config=self.raw_config,
            )
            for r in raw_result["reasons"]:
                reasons.append(f"Raw signal check failed: {r}")
            if raw_result["blink_count"] is not None:
                unmeasured.discard("blink_count")
            if raw_result["emg_rel"] is not None and math.isfinite(raw_result["emg_rel"]):
                unmeasured.discard("emg_power")
            if raw_result["contact_verified"]:
                unmeasured.discard("contact_quality")

        measured = [f for f in QUALITY_FIELDS if f not in unmeasured]
        unmeasured_list = [f for f in QUALITY_FIELDS if f in unmeasured]
        if not unmeasured_list:
            provenance = QualityProvenance.MEASURED
        elif not measured:
            provenance = QualityProvenance.NOT_MEASURED
        else:
            provenance = QualityProvenance.PARTIAL
        if unmeasured_list:
            notes.append(
                "Quality fields not measured by the source (not checked): "
                + ", ".join(unmeasured_list)
            )

        if self.unmeasured_policy == "reject" and "contact_quality" in unmeasured:
            reasons.append("Electrode contact not measured by the source (policy: reject)")

        status = QualityGateResult.INDETERMINATE if reasons else QualityGateResult.USABLE

        return QualityEvaluation(
            status=status,
            reasons=reasons,
            contact_quality=contact if contact is not None and "contact_quality" not in unmeasured else float("nan"),
            imu_motion=motion if motion is not None and "imu_motion" not in unmeasured else float("nan"),
            provenance=provenance,
            measured_fields=measured,
            unmeasured_fields=unmeasured_list,
            notes=notes,
            raw_quality=raw_result,
        )
