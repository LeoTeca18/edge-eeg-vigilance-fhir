"""Raw-signal artifact detector for a single frontal channel (Fp1) at 512 Hz.

WHY THIS MODULE EXISTS
----------------------
The legacy ``QualityGate`` only compares pre-computed window fields
(``contact_quality``, ``imu_motion``, ``blink_count``, ``emg_power``).  When
the gateway receives the raw ThinkGear stream it has to compute those quality
signals itself.  ``assess_raw_window`` does that as a *pure function* over one
window of raw ADC counts plus (optionally) the POOR_SIGNAL and eSense values
received during the same window.

HONESTY RULE FOR POOR_SIGNAL
----------------------------
POOR_SIGNAL that is *absent* (e.g. a replay of app exports, which do not carry
the field) is NOT the same as POOR_SIGNAL = 0.  Absent means electrode contact
could not be verified: the window gets ``quality_status = "unknown"`` and
``quality_ok = False`` even if every raw-signal check passed.  The caller can
still read ``raw_checks_ok`` explicitly; it never receives a silent "ok".

OUTPUT (flat dict, C2-compatible names where C2 defines them)
--------------------------------------------------------------
``quality_ok`` (bool), ``quality_status`` ("ok" | "rejected" | "unknown"),
``reason`` / ``quality_reason`` (first failing reason by priority, "ok" or
"unknown"), ``reasons`` (all failing reasons, priority order),
``contact_verified``, ``raw_checks_ok`` and the metrics listed in
``_empty_metrics``.

Reason priority (first one wins, documented contract)::

    off_head > gap > clipping > poor_signal > esense_zero > motion > emg > blink

This extends the C2 v1 order (off_head > gap > clipping > poor_signal >
motion > emg > blink) with ``esense_zero`` and with the non-failure state
``unknown`` (contact not verifiable).  ``motion`` is kept in the order for
compatibility but is never produced here: a single Fp1 channel behind a
~3 Hz hardware high-pass (TGAM datasheet) without a gyroscope gives no
reliable motion signature.  ``motion_flag`` is therefore ``None``
(not measured), never ``False``.

THRESHOLDS
----------
Every default lives in ``RawQualityConfig`` with its justification (source URL
or INFERENCE with confidence).  They can be overridden in the ``quality.raw``
subsection of ``config/config.yaml`` (see ``load_raw_quality_config``).

This module describes signal quality only.  It makes no statement about any
health or mental state of the wearer.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

import numpy as np
from pydantic import BaseModel, Field
from scipy import signal as sps

SCHEMA = "brainpause.raw_quality.v1"

# NeuroSky conversion for TGAT/TGAM-based hardware:
#   volts = rawValue * (1.8 / 4096) / 2000
# https://support.neurosky.com/kb/science/how-to-convert-raw-values-to-voltage
UV_PER_COUNT: float = 1.8 / 4096 / 2000 * 1e6  # = 0.2197265625 uV per count

REASON_PRIORITY: tuple = (
    "off_head",
    "gap",
    "clipping",
    "poor_signal",
    "esense_zero",
    "motion",
    "emg",
    "blink",
)


class RawQualityConfig(BaseModel):
    """Thresholds of the raw-signal artifact detector.

    Each ``description`` states where the default comes from.  INFERENCE
    values must be recalibrated on Lee et al. (2026, Sci Data,
    doi:10.1038/s41597-026-06962-5, BrainLink Pro) and on bench recordings.
    """

    # --- ADC range / clipping -------------------------------------------
    adc_min_counts: int = Field(
        default=-2048,
        description=(
            "ThinkGear Serial Stream Guide: 'ThinkGear ASIC may only report raw "
            "waves that fall between approximately -2048 to 2047' "
            "(https://cdn.hackaday.io/files/11146476870464/ThinkGearSerialStreamGuide.pdf). "
            "Values beyond this range are also counted as clipped."
        ),
    )
    adc_max_counts: int = Field(default=2047, description="See adc_min_counts.")
    clip_margin_counts: int = Field(
        default=8,
        description=(
            "Samples within this distance of a rail count as clipped "
            "(8 counts = 1.8 uV). INFERENCE (confidence medium): absorbs rail "
            "jitter without touching the physiological range."
        ),
    )
    clip_frac_max: float = Field(
        default=0.01,
        description=(
            "Reject when more than 1 % of samples sit at a rail (~40 ms in a "
            "4 s window). INFERENCE (confidence medium): a few rail samples "
            "already corrupt the Welch spectrum of the window."
        ),
    )

    # --- Flat line (loss of contact without POOR_SIGNAL) ----------------
    flat_std_max_uv: float = Field(
        default=0.5,
        description=(
            "Window standard deviation below 0.5 uV (~2 counts) is treated as a "
            "flat line / frozen stream. INFERENCE (confidence medium): frontal "
            "dry-electrode signals are in the tens of uV."
        ),
    )
    flat_zero_diff_frac_max: float = Field(
        default=0.95,
        description=(
            "More than 95 % of consecutive samples identical = flat. "
            "INFERENCE (confidence medium)."
        ),
    )

    # --- POOR_SIGNAL ---------------------------------------------------
    poor_signal_off_head_value: int = Field(
        default=200,
        description=(
            "ThinkGear Serial Stream Guide: 'A value of 200 has a special "
            "meaning, specifically that the ThinkGear electrodes aren't "
            "contacting a person's skin.'"
        ),
    )
    poor_signal_nonzero_frac_max: float = Field(
        default=0.5,
        description=(
            "Reject when POOR_SIGNAL > 0 in more than 50 % of the values of the "
            "window. Guide: 'Any non-zero value indicates that some sort of "
            "noise contamination is detected.' The 50 % fraction is INFERENCE "
            "(confidence low): chosen to avoid rejecting a 4 s window for a "
            "single noisy 1 Hz report; calibrate on bench data."
        ),
    )

    # --- Blinks --------------------------------------------------------
    blink_lowpass_hz: float = Field(
        default=7.0,
        description=(
            "Blink detector works on the < 7 Hz component (slow, large frontal "
            "deflection). INFERENCE (confidence medium)."
        ),
    )
    blink_k_mad: float = Field(
        default=5.0,
        description=(
            "Event when |low-band| > k x robust sigma (1.4826 x MAD). k = 5 "
            "follows the role contract ('k x MAD'); value INFERENCE "
            "(confidence medium)."
        ),
    )
    blink_abs_min_uv: float = Field(
        default=40.0,
        description=(
            "Absolute floor of the blink threshold (40 uV ~ 182 counts, measured "
            "on the < 7 Hz component AFTER the ~3 Hz hardware high-pass, which "
            "shrinks a 100 uV blink to roughly 40-60 uV in the synthetic model) "
            "so that quiet windows do not turn small waves into blinks. "
            "INFERENCE (confidence low); set on the synthetic dev seed 0, "
            "reported on seed 1; recalibrate on Lee et al. 2026."
        ),
    )
    blink_min_dur_s: float = Field(
        default=0.03,
        description="Shortest supra-threshold run counted as a blink. INFERENCE (confidence medium).",
    )
    blink_max_dur_s: float = Field(
        default=0.6,
        description="Longest supra-threshold run counted as a blink. INFERENCE (confidence medium).",
    )
    blink_merge_gap_s: float = Field(
        default=0.12,
        description="Runs closer than this are merged into one event. INFERENCE (confidence medium).",
    )
    blink_rate_max_per_min: float = Field(
        default=30.0,
        description=(
            "Reject the window only for blink BURSTS: more blinks than "
            "30/min x window duration (2 in a 4 s window). Bentivoglio et al., "
            "1997, Mov Disord, doi:10.1002/mds.870120629: mean blink rate "
            "17/min at rest, 26/min in conversation. Rejecting every blink "
            "would discard most windows (4 s windows overlap by 75 %). The "
            "30/min cut is INFERENCE (confidence medium)."
        ),
    )

    # --- EMG -----------------------------------------------------------
    emg_band_hz: tuple = Field(
        default=(30.0, 45.0),
        description=(
            "Muscle band. Goncharova et al., 2003, Clin Neurophysiol, "
            "doi:10.1016/S1388-2457(03)00093-2: frontalis EMG is broadband with "
            "maximum amplitude at 20-30 Hz frontally. Upper edge 45 Hz keeps the "
            "60 Hz mains line (Brazil) out of the ratio."
        ),
    )
    total_band_hz: tuple = Field(
        default=(1.0, 45.0), description="Denominator band of emg_rel (C2 contract)."
    )
    emg_rel_max: float = Field(
        default=0.30,
        description=(
            "Reject when P(30-45 Hz) / P(1-45 Hz) > 0.30. INFERENCE (confidence "
            "low): a pure 1/f spectrum gives ~0.11, 1/f^2 ~0.01; replace by the "
            "per-participant p95 of rest (calibrate_emg_threshold)."
        ),
    )

    # --- eSense --------------------------------------------------------
    esense_zero_check: bool = Field(
        default=True,
        description=(
            "Flag windows where every available attention and meditation value "
            "is 0. Guide: 'An eSense meter value of 0 is a special value "
            "indicating the ThinkGear is unable to calculate an eSense level'. "
            "NeuroSky KB: with prolonged poorsignal > 0, 'attention and "
            "meditation will report 0' "
            "(https://support.neurosky.com/kb/development-2/poorsignal-greater-than-0). "
            "Caveat: eSense also reads 0 during the first seconds after start."
        ),
    )

    # --- Window length -------------------------------------------------
    min_duration_s: float = Field(
        default=1.0,
        description="Below 1 s the Welch estimate (1 s segments) is not computable -> 'gap'.",
    )


def load_raw_quality_config(config_path: str = "config/config.yaml") -> RawQualityConfig:
    """Reads the optional ``quality.raw`` subsection of the YAML config.

    ``src.config_loader.QualityConfig`` ignores unknown keys, so this nested
    subsection does not change the legacy gate.  Missing file or section ->
    defaults.
    """
    path = Path(config_path)
    if not path.exists():
        return RawQualityConfig()
    import yaml

    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    raw_section = ((data.get("quality") or {}).get("raw")) or {}
    for key in ("emg_band_hz", "total_band_hz"):
        if key in raw_section and raw_section[key] is not None:
            raw_section[key] = tuple(raw_section[key])
    return RawQualityConfig(**raw_section)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _robust_sigma(x: np.ndarray) -> float:
    med = np.median(x)
    return float(1.4826 * np.median(np.abs(x - med)))


def _band_power(freqs: np.ndarray, psd: np.ndarray, band: Sequence[float]) -> float:
    lo, hi = float(band[0]), float(band[1])
    mask = (freqs >= lo) & (freqs < hi)
    if not mask.any():
        return 0.0
    return float(np.trapezoid(psd[mask], freqs[mask])) if mask.sum() > 1 else float(psd[mask].sum())


def compute_emg_rel(x: np.ndarray, fs_hz: float, config: RawQualityConfig) -> float:
    """P(emg band) / P(total band) from a Welch PSD with 1 s Hann segments."""
    nperseg = int(min(len(x), round(fs_hz)))
    freqs, psd = sps.welch(x, fs=fs_hz, nperseg=nperseg, detrend="constant")
    total = _band_power(freqs, psd, config.total_band_hz)
    if total <= 0 or not math.isfinite(total):
        return float("nan")
    return _band_power(freqs, psd, config.emg_band_hz) / total


def _runs(mask: np.ndarray) -> List[tuple]:
    """Start/stop (exclusive) indices of True runs."""
    if not mask.any():
        return []
    padded = np.concatenate(([False], mask, [False]))
    edges = np.flatnonzero(np.diff(padded.astype(np.int8)))
    return list(zip(edges[0::2], edges[1::2]))


def detect_blinks(x_uv: np.ndarray, fs_hz: float, config: RawQualityConfig,
                  baseline_sigma_uv: Optional[float] = None) -> Dict[str, Any]:
    """Counts slow, large deflections in the < ``blink_lowpass_hz`` component.

    The low-pass is zero-phase *inside the window* (scipy ``sosfiltfilt``):
    it uses only samples of the current window, so the window-level output
    stays causal with respect to the stream.

    Args:
        x_uv: window in microvolts (mean removed by the caller).
        baseline_sigma_uv: optional session-level robust sigma of the low
            band (e.g. from rest).  When ``None`` the window's own MAD is used.
    """
    sos = sps.butter(4, config.blink_lowpass_hz, btype="lowpass", fs=fs_hz, output="sos")
    padlen = min(3 * (2 * len(sos) + 1), len(x_uv) - 1)
    low = sps.sosfiltfilt(sos, x_uv, padlen=padlen)
    low = low - np.median(low)
    if baseline_sigma_uv is not None:
        sigma = baseline_sigma_uv
    else:
        # Two-pass robust sigma: drop samples beyond 3 sigma (the blinks
        # themselves) before re-estimating, so that a burst of blinks does not
        # inflate its own threshold.
        sigma = _robust_sigma(low)
        keep = np.abs(low) <= 3.0 * sigma
        if keep.mean() > 0.5:
            sigma = _robust_sigma(low[keep])
    threshold = max(config.blink_k_mad * sigma, config.blink_abs_min_uv)
    runs = _runs(np.abs(low) > threshold)
    # merge runs separated by short gaps (biphasic blink after hardware high-pass)
    merge_gap = int(round(config.blink_merge_gap_s * fs_hz))
    merged: List[list] = []
    for start, stop in runs:
        if merged and start - merged[-1][1] <= merge_gap:
            merged[-1][1] = stop
        else:
            merged.append([start, stop])
    min_len = config.blink_min_dur_s * fs_hz
    max_len = config.blink_max_dur_s * fs_hz
    blinks = [r for r in merged if min_len <= (r[1] - r[0]) <= max_len]
    long_events = [r for r in merged if (r[1] - r[0]) > max_len]
    return {
        "blink_count": len(blinks),
        "blink_threshold_uv": float(threshold),
        "long_lowfreq_event_count": len(long_events),
    }


def calibrate_emg_threshold(rest_windows: Iterable[np.ndarray], fs_hz: float = 512.0,
                            config: Optional[RawQualityConfig] = None,
                            percentile: float = 95.0) -> float:
    """Per-participant EMG threshold = p``percentile`` of ``emg_rel`` at rest.

    Implements the role contract ("emg_rel above the p95 of rest").  Returns
    NaN when no usable rest window is given.
    """
    cfg = config or RawQualityConfig()
    values = []
    for w in rest_windows:
        x = np.asarray(w, dtype=float)
        if x.size < cfg.min_duration_s * fs_hz or not np.isfinite(x).all():
            continue
        values.append(compute_emg_rel((x - x.mean()) * UV_PER_COUNT, fs_hz, cfg))
    values = [v for v in values if math.isfinite(v)]
    return float(np.percentile(values, percentile)) if values else float("nan")


def _empty_metrics(n: int, fs_hz: float) -> Dict[str, Any]:
    return {
        "n_samples": int(n),
        "fs_hz": float(fs_hz),
        "duration_s": float(n / fs_hz) if fs_hz > 0 else float("nan"),
        "nonfinite_frac": float("nan"),
        "signal_std_uv": float("nan"),
        "flat_flag": None,
        "clip_frac": float("nan"),
        "poor_signal_available": False,
        "poor_signal_n": 0,
        "poor_signal_max": None,
        "poor_signal_nonzero_frac": None,
        "off_head_flag": None,
        "esense_available": False,
        "esense_zero_flag": None,
        "blink_count": None,
        "blink_threshold_uv": float("nan"),
        "long_lowfreq_event_count": None,
        "motion_flag": None,  # not measurable from one Fp1 channel without gyro
        "emg_rel": float("nan"),
    }


def _clean_int_list(values: Optional[Iterable[Any]]) -> Optional[List[int]]:
    """None/empty -> None (absent).  NaN/None entries are dropped."""
    if values is None:
        return None
    out = []
    for v in values:
        if v is None:
            continue
        try:
            fv = float(v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(fv):
            out.append(int(round(fv)))
    return out or None


def _esense_values(esense: Optional[Iterable[Mapping[str, Any]]]) -> List[float]:
    vals: List[float] = []
    if not esense:
        return vals
    for row in esense:
        for key in ("attention", "meditation"):
            v = row.get(key) if isinstance(row, Mapping) else None
            if v is None:
                continue
            try:
                fv = float(v)
            except (TypeError, ValueError):
                continue
            if math.isfinite(fv):
                vals.append(fv)
    return vals


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def assess_raw_window(
    raw_counts: Any,
    fs_hz: float = 512.0,
    poor_signal: Optional[Iterable[Any]] = None,
    esense: Optional[Iterable[Mapping[str, Any]]] = None,
    config: Optional[RawQualityConfig] = None,
    baseline_blink_sigma_uv: Optional[float] = None,
) -> Dict[str, Any]:
    """Assesses one window of raw Fp1 ADC counts.  Pure function.

    Args:
        raw_counts: 1-D array-like of raw ADC counts (C1a ``raw_counts``).
        fs_hz: sampling rate (TGAM ASIC: 512/s per the Serial Stream Guide).
        poor_signal: POOR_SIGNAL values (0-255) received during the window.
            ``None`` or empty = ABSENT (contact not verifiable), which is
            different from a list of zeros.
        esense: C1b-like dicts with ``attention`` / ``meditation`` (optional).
        config: thresholds; defaults to ``RawQualityConfig()``.
        baseline_blink_sigma_uv: optional session robust sigma of the
            blink band (otherwise the window's own MAD).

    Returns:
        Flat dict (see module docstring).
    """
    cfg = config or RawQualityConfig()
    x = np.asarray(raw_counts, dtype=float).ravel()
    n = x.size
    m = _empty_metrics(n, fs_hz)
    reasons: set = set()

    # --- POOR_SIGNAL (independent of the raw samples) --------------------
    ps = _clean_int_list(poor_signal)
    contact_verified = ps is not None
    if ps is not None:
        arr = np.asarray(ps)
        m["poor_signal_available"] = True
        m["poor_signal_n"] = int(arr.size)
        m["poor_signal_max"] = int(arr.max())
        m["poor_signal_nonzero_frac"] = float(np.mean(arr > 0))
        m["off_head_flag"] = bool(np.any(arr == cfg.poor_signal_off_head_value))
        if m["off_head_flag"]:
            reasons.add("off_head")
        if m["poor_signal_nonzero_frac"] > cfg.poor_signal_nonzero_frac_max:
            reasons.add("poor_signal")

    # --- eSense --------------------------------------------------------
    es_vals = _esense_values(esense)
    if es_vals:
        m["esense_available"] = True
        m["esense_zero_flag"] = bool(all(v == 0 for v in es_vals))
        if cfg.esense_zero_check and m["esense_zero_flag"]:
            reasons.add("esense_zero")

    # --- Raw samples ---------------------------------------------------
    finite = np.isfinite(x) if n else np.zeros(0, dtype=bool)
    m["nonfinite_frac"] = float(1.0 - finite.mean()) if n else 1.0
    raw_computable = n >= cfg.min_duration_s * fs_hz and n > 0 and finite.all()
    if not raw_computable:
        reasons.add("gap")
    else:
        rail_hi = cfg.adc_max_counts - cfg.clip_margin_counts
        rail_lo = cfg.adc_min_counts + cfg.clip_margin_counts
        m["clip_frac"] = float(np.mean((x >= rail_hi) | (x <= rail_lo)))
        if m["clip_frac"] > cfg.clip_frac_max:
            reasons.add("clipping")

        x_uv = (x - x.mean()) * UV_PER_COUNT
        m["signal_std_uv"] = float(x_uv.std())
        zero_diff_frac = float(np.mean(np.diff(x) == 0)) if n > 1 else 1.0
        m["flat_flag"] = bool(
            m["signal_std_uv"] < cfg.flat_std_max_uv or zero_diff_frac > cfg.flat_zero_diff_frac_max
        )
        if m["flat_flag"]:
            reasons.add("off_head")
        else:
            m["emg_rel"] = float(compute_emg_rel(x_uv, fs_hz, cfg))
            if math.isfinite(m["emg_rel"]) and m["emg_rel"] > cfg.emg_rel_max:
                reasons.add("emg")
            b = detect_blinks(x_uv, fs_hz, cfg, baseline_blink_sigma_uv)
            m.update(b)
            max_blinks = cfg.blink_rate_max_per_min * (n / fs_hz) / 60.0
            if b["blink_count"] > max_blinks:
                reasons.add("blink")

    ordered = [r for r in REASON_PRIORITY if r in reasons]
    raw_checks_ok = not ordered
    if ordered:
        status, reason = "rejected", ordered[0]
    elif not contact_verified:
        status, reason = "unknown", "unknown"
    else:
        status, reason = "ok", "ok"

    out: Dict[str, Any] = {
        "schema": SCHEMA,
        "quality_ok": status == "ok",
        "quality_status": status,
        "reason": reason,
        "quality_reason": reason,
        "reasons": ordered,
        "contact_verified": contact_verified,
        "raw_checks_ok": raw_checks_ok,
    }
    out.update(m)
    return out


# ===========================================================================
# Synthetic validation harness (NOT used at runtime)
# ===========================================================================
# Generates synthetic Fp1-like windows with controlled artifact injection and
# reports per-artifact sensitivity / specificity of assess_raw_window.
# Independent of the a01 generator on purpose.  Reproduce with:
#     python -m src.raw_quality --validate --n 300 --seed 1
# ---------------------------------------------------------------------------

ARTIFACT_TYPES = (
    "clean",
    "off_head_ps200",
    "flat_no_ps",
    "poor_signal",
    "clipping",
    "blink_single",
    "blink_burst",
    "emg",
    "esense_zero",
)

# artifact type -> detector reason that must fire on it
EXPECTED_REASON = {
    "off_head_ps200": "off_head",
    "flat_no_ps": "off_head",
    "poor_signal": "poor_signal",
    "clipping": "clipping",
    "blink_single": None,  # detection only (blink_count >= 1), not a rejection
    "blink_burst": "blink",
    "emg": "emg",
    "esense_zero": "esense_zero",
}


def _colored_noise(n: int, beta: float, rng: np.random.Generator) -> np.ndarray:
    spec = rng.normal(size=n // 2 + 1) + 1j * rng.normal(size=n // 2 + 1)
    f = np.fft.rfftfreq(n)
    f[0] = f[1]
    spec *= f ** (-beta / 2.0)
    x = np.fft.irfft(spec, n)
    return x / x.std()


def synth_background_uv(n: int, fs: float, rng: np.random.Generator) -> np.ndarray:
    """Clean frontal-like background in uV: 1/f^beta + alpha + noise + 60 Hz."""
    t = np.arange(n) / fs
    beta = rng.uniform(1.0, 2.0)
    x = rng.uniform(10.0, 25.0) * _colored_noise(n, beta, rng)
    alpha_f = rng.uniform(8.5, 11.5)
    env = 1.0 + 0.5 * np.sin(2 * np.pi * rng.uniform(0.1, 0.5) * t + rng.uniform(0, 2 * np.pi))
    x += rng.uniform(2.0, 10.0) * env * np.sin(2 * np.pi * alpha_f * t + rng.uniform(0, 2 * np.pi))
    x += rng.uniform(0.5, 1.5) * rng.normal(size=n)  # amplifier noise
    x += rng.uniform(0.0, 5.0) * np.sin(2 * np.pi * 60.0 * t + rng.uniform(0, 2 * np.pi))
    return x


def _blink_uv(n: int, fs: float, center_s: float, amp_uv: float, dur_s: float) -> np.ndarray:
    t = np.arange(n) / fs
    half = dur_s / 2.0
    w = np.zeros(n)
    m = np.abs(t - center_s) <= half
    w[m] = 0.5 * (1 + np.cos(np.pi * (t[m] - center_s) / half))  # raised cosine
    return amp_uv * w


def _hardware_highpass(x: np.ndarray, fs: float, fc: float = 3.0) -> np.ndarray:
    """1st-order high-pass at 3 Hz mimicking the TGAM '3-100Hz' band (datasheet).
    INFERENCE (confidence medium) that BrainLink uses the same front end."""
    b, a = sps.butter(1, fc, btype="highpass", fs=fs)
    return sps.lfilter(b, a, x)


def _to_counts(x_uv: np.ndarray, cfg: RawQualityConfig) -> np.ndarray:
    c = np.round(x_uv / UV_PER_COUNT)
    return np.clip(c, cfg.adc_min_counts, cfg.adc_max_counts).astype(np.int16)


def synth_window(kind: str, rng: np.random.Generator, fs: float = 512.0,
                 win_s: float = 4.0, cfg: Optional[RawQualityConfig] = None) -> Dict[str, Any]:
    """One synthetic window with a single injected artifact of type ``kind``.

    Returns dict(raw_counts, poor_signal, esense, params).  Clean windows get
    POOR_SIGNAL = 0 (measured) so that the 'unknown' path is not confounded.
    """
    cfg = cfg or RawQualityConfig()
    n = int(round(fs * win_s))
    n_ps = max(1, int(round(win_s)))  # ~1 Hz POOR_SIGNAL reports
    x = synth_background_uv(n, fs, rng)
    ps = [0] * n_ps
    esense = [{"attention": int(rng.integers(20, 90)), "meditation": int(rng.integers(20, 90))}
              for _ in range(n_ps)]
    params: Dict[str, Any] = {}

    if kind == "off_head_ps200":
        ps = [200] * n_ps
        x = rng.uniform(50, 400) * _colored_noise(n, rng.uniform(0.0, 1.0), rng)  # floating input
    elif kind == "flat_no_ps":
        level = rng.uniform(-1500, 1500)
        counts = np.full(n, int(level), dtype=np.int16)
        jitter = rng.random(n) < rng.uniform(0.0, 0.03)  # occasional 1-count jitter
        counts[jitter] += 1
        return {"raw_counts": counts, "poor_signal": None, "esense": None,
                "params": {"level_counts": int(level)}}
    elif kind == "poor_signal":
        k = int(rng.integers(n_ps // 2 + 1, n_ps + 1))  # strictly > 50 % nonzero
        idx = rng.choice(n_ps, size=k, replace=False)
        for i in idx:
            ps[i] = int(rng.integers(1, 200))
        params["nonzero_frac"] = k / n_ps
    elif kind == "clipping":
        # ADC saturation: a rail plateau of 60-500 ms (> the 40 ms rejection
        # limit), applied after the analog front end (see below).
        dur = rng.uniform(0.06, 0.5)
        start = int(rng.integers(0, n - int(dur * fs)))
        params.update(dur_s=dur, start=start, rail=int(rng.choice([-1, 1])))
    elif kind in ("blink_single", "blink_burst"):
        k = 1 if kind == "blink_single" else int(rng.integers(3, 6))
        centers = np.sort(rng.uniform(0.3, win_s - 0.3, size=k))
        if k > 1:  # enforce >= 0.5 s spacing
            centers = np.linspace(0.3, win_s - 0.3, k) + rng.uniform(-0.1, 0.1, size=k)
        sign = rng.choice([-1, 1])
        amps = rng.uniform(100.0, 350.0, size=k)
        for c, a in zip(centers, amps):
            x = x + _blink_uv(n, fs, c, sign * a, rng.uniform(0.2, 0.4))
        params.update(n_blinks=k, max_amp_uv=float(amps.max()))
    elif kind == "emg":
        b, a = sps.butter(4, [20.0, 150.0], btype="bandpass", fs=fs)
        e = sps.lfilter(b, a, rng.normal(size=n))
        rms = rng.uniform(5.0, 30.0)
        x = x + rms * e / e.std()
        params["emg_rms_uv"] = rms
    elif kind == "esense_zero":
        esense = [{"attention": 0, "meditation": 0} for _ in range(n_ps)]
    elif kind != "clean":
        raise ValueError(f"unknown artifact type {kind!r}")

    x = _hardware_highpass(x, fs)
    counts = _to_counts(x, cfg)
    if kind == "clipping":
        seg = slice(params["start"], params["start"] + int(params["dur_s"] * fs))
        counts[seg] = cfg.adc_max_counts if params["rail"] > 0 else cfg.adc_min_counts
    return {"raw_counts": counts, "poor_signal": ps, "esense": esense, "params": params}


def _fires(kind: str, res: Dict[str, Any]) -> bool:
    if kind == "blink_single":
        return (res.get("blink_count") or 0) >= 1
    return EXPECTED_REASON[kind] in res["reasons"]


def run_synthetic_validation(n_per_type: int = 300, seed: int = 1, fs: float = 512.0,
                             win_s: float = 4.0,
                             config: Optional[RawQualityConfig] = None) -> Dict[str, Any]:
    """Sensitivity per artifact type and specificity of each detector on clean windows."""
    cfg = config or RawQualityConfig()
    rng = np.random.default_rng(seed)
    results: Dict[str, List[Dict[str, Any]]] = {}
    for kind in ARTIFACT_TYPES:
        rows = []
        for _ in range(n_per_type):
            w = synth_window(kind, rng, fs, win_s, cfg)
            res = assess_raw_window(w["raw_counts"], fs, w["poor_signal"], w["esense"], cfg)
            res["_params"] = w["params"]
            rows.append(res)
        results[kind] = rows

    clean = results["clean"]
    table = []
    for kind in ARTIFACT_TYPES[1:]:
        rows = results[kind]
        sens = float(np.mean([_fires(kind, r) for r in rows]))
        spec = float(np.mean([not _fires(kind, r) for r in clean]))
        first = {}
        for r in rows:
            first[r["reason"]] = first.get(r["reason"], 0) + 1
        table.append({
            "artifact": kind,
            "detector": "blink_count>=1" if kind == "blink_single" else EXPECTED_REASON[kind],
            "n_pos": len(rows),
            "n_neg": len(clean),
            "sensitivity": sens,
            "specificity": spec,
            "rejected_any_frac": float(np.mean([not r["quality_ok"] for r in rows])),
            "first_reason_counts": first,
        })
    emg_rows = results["emg"]
    low = [r for r in emg_rows if r["_params"]["emg_rms_uv"] < 10.0]

    # Per-participant calibration path of the role contract: threshold = p95 of
    # emg_rel over 60 clean "rest" windows drawn from an independent stream.
    rest_rng = np.random.default_rng(seed + 10_000)
    rest = [synth_window("clean", rest_rng, fs, win_s, cfg)["raw_counts"] for _ in range(60)]
    emg_thr_cal = calibrate_emg_threshold(rest, fs, cfg)
    emg_cal = {
        "threshold": emg_thr_cal,
        "sensitivity": float(np.mean([r["emg_rel"] > emg_thr_cal for r in emg_rows])),
        "specificity": float(np.mean([not (r["emg_rel"] > emg_thr_cal) for r in clean])),
        "sensitivity_low_intensity": float(np.mean([r["emg_rel"] > emg_thr_cal for r in low])) if low else float("nan"),
    }

    # Blink detection by injected amplitude (before the hardware high-pass).
    blink_bins = []
    singles = results["blink_single"]
    for lo, hi in ((100.0, 175.0), (175.0, 250.0), (250.0, 350.0)):
        sel = [r for r in singles if lo <= r["_params"]["max_amp_uv"] < hi]
        blink_bins.append({
            "amp_range_uv": (lo, hi),
            "n": len(sel),
            "sensitivity": float(np.mean([_fires("blink_single", r) for r in sel])) if sel else float("nan"),
        })
    burst_count_err = [abs((r.get("blink_count") or 0) - r["_params"]["n_blinks"]) for r in results["blink_burst"]]
    summary = {
        "seed": seed,
        "n_per_type": n_per_type,
        "fs_hz": fs,
        "win_s": win_s,
        "clean_false_rejection_frac": float(np.mean([not r["quality_ok"] for r in clean])),
        "clean_reason_counts": {k: sum(1 for r in clean if r["reason"] == k)
                                for k in {r["reason"] for r in clean}},
        "clean_emg_rel_p95": float(np.percentile([r["emg_rel"] for r in clean], 95)),
        "emg_low_intensity_sensitivity": float(np.mean([_fires("emg", r) for r in low])) if low else float("nan"),
        "emg_low_intensity_n": len(low),
        "emg_calibrated": emg_cal,
        "blink_by_amplitude": blink_bins,
        "blink_burst_mean_abs_count_error": float(np.mean(burst_count_err)),
        "table": table,
    }
    return summary


def format_validation_markdown(summary: Dict[str, Any]) -> str:
    lines = [
        f"seed={summary['seed']}, n per type={summary['n_per_type']}, "
        f"fs={summary['fs_hz']:.0f} Hz, window={summary['win_s']:.1f} s",
        "",
        "| injected artifact | detector | n pos | n neg (clean) | sensitivity | specificity | rejected (any reason) | first reason (counts) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in summary["table"]:
        fr = ", ".join(f"{k}: {v}" for k, v in sorted(row["first_reason_counts"].items()))
        lines.append(
            f"| {row['artifact']} | {row['detector']} | {row['n_pos']} | {row['n_neg']} | "
            f"{row['sensitivity']:.3f} | {row['specificity']:.3f} | {row['rejected_any_frac']:.3f} | {fr} |"
        )
    lines += [
        "",
        f"Clean windows rejected for any reason: {summary['clean_false_rejection_frac']:.3f} "
        f"(reasons: {summary['clean_reason_counts']})",
        f"Clean-window emg_rel p95: {summary['clean_emg_rel_p95']:.3f}",
        f"EMG sensitivity at low intensity (RMS < 10 uV, n = {summary['emg_low_intensity_n']}): "
        f"{summary['emg_low_intensity_sensitivity']:.3f}",
        f"EMG with per-participant calibration (threshold = p95 of 60 clean rest windows = "
        f"{summary['emg_calibrated']['threshold']:.3f}): sensitivity "
        f"{summary['emg_calibrated']['sensitivity']:.3f}, specificity "
        f"{summary['emg_calibrated']['specificity']:.3f}, low-intensity sensitivity "
        f"{summary['emg_calibrated']['sensitivity_low_intensity']:.3f}",
        "Single-blink detection by injected amplitude (before the 3 Hz high-pass): "
        + "; ".join(f"{b['amp_range_uv'][0]:.0f}-{b['amp_range_uv'][1]:.0f} uV: "
                    f"{b['sensitivity']:.3f} (n = {b['n']})" for b in summary["blink_by_amplitude"]),
        f"Blink-burst windows (3-5 blinks): mean |counted - injected| = "
        f"{summary['blink_burst_mean_abs_count_error']:.2f} blinks",
    ]
    return "\n".join(lines)


def _main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse

    p = argparse.ArgumentParser(description="Synthetic validation of the raw quality detector.")
    p.add_argument("--validate", action="store_true", help="run the synthetic validation")
    p.add_argument("--n", type=int, default=300, help="windows per artifact type")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--win-s", type=float, default=4.0)
    p.add_argument("--config", default=None, help="YAML with a quality.raw subsection")
    args = p.parse_args(argv)
    if not args.validate:
        p.print_help()
        return 0
    cfg = load_raw_quality_config(args.config) if args.config else RawQualityConfig()
    print(format_validation_markdown(run_synthetic_validation(args.n, args.seed, win_s=args.win_s, config=cfg)))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_main())
