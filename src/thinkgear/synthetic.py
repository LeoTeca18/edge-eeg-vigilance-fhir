"""Streaming synthetic single-channel frontal signal with labelled artefacts.

Purpose: exercise the ThinkGear parser, the window assembler and (above all)
the raw-signal quality filter WITHOUT hardware, with a ground truth of every
injected artefact so the filter can be scored.

Signal model (all amplitudes in ADC counts, the unit of the 0x80 RAW code;
no conversion to microvolts is attempted):

* background: 1/f ("pink") noise, Paul Kellet's streaming filter;
* alpha: narrow-band ~10 Hz oscillation (2nd-order resonator driven by white
  noise), large during eyes-closed periods, small with eyes open;
* blinks: slow, large, positive half-cosine deflections (~300 ms), eyes open only;
* EMG bursts: high-pass (> ~30 Hz) noise bursts of 0.5-2 s;
* contact loss: large slow drift + clipping, POOR_SIGNAL = 200 for every
  1-s frame that overlaps the loss interval (otherwise POOR_SIGNAL = 0).

POOR_SIGNAL deliberately does NOT reveal blinks or EMG, so a raw-based filter
cannot cheat by reading it.

ASIC band powers (0x83) are computed every second from the last 512 raw
samples with the band edges of the ThinkGear guide, so they are coherent with
the raw signal (alpha bands rise with eyes closed). Their scale is arbitrary,
as on the device (guide: values are "only useful relative to each other").

INFERENCE (confidence medium): the absolute magnitudes chosen here (raw std
~30-60 counts, blink ~500 counts, ASIC values 1e3-1e6) are plausible for a
TGAM but have not been checked against a recording; tune them on Monday.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.signal import lfilter, lfilter_zi

from src.thinkgear.parser import ASIC_BAND_EDGES_HZ, ASIC_BAND_NAMES, UINT24_MAX

ASIC_MIN, ASIC_MAX = -2048, 2047


@dataclass
class SyntheticConfig:
    fs_hz: int = 512
    seed: int = 7
    eyes_open_s: float = 40.0
    eyes_closed_s: float = 20.0
    blink_rate_per_min: float = 15.0
    emg_burst_rate_per_min: float = 2.0
    contact_loss_rate_per_min: float = 0.5
    contact_loss_duration_s: Tuple[float, float] = (2.0, 5.0)
    background_std_counts: float = 30.0
    alpha_amp_open_counts: float = 8.0
    alpha_amp_closed_counts: float = 60.0
    blink_amp_counts: Tuple[float, float] = (350.0, 700.0)
    emg_std_counts: float = 70.0
    asic_scale: float = 1.0
    # Optional explicit schedule: list of [start_s, end_s] eyes-closed periods.
    # When set, it replaces the open/closed alternation.
    eyes_closed_periods_s: Optional[List[Tuple[float, float]]] = None


@dataclass
class ArtifactEvent:
    kind: str  # "eyes_closed" | "blink" | "emg" | "contact_loss"
    start_sample: int
    end_sample: int  # exclusive

    def as_dict(self) -> Dict[str, object]:
        return {"kind": self.kind, "start_sample": self.start_sample, "end_sample": self.end_sample}


@dataclass
class SecondBlock:
    """One second of synthetic data, as the device would emit it."""

    first_sample: int
    raw: np.ndarray  # int16, fs_hz samples
    poor_signal: int
    asic_bands: Dict[str, int]


class SyntheticSignal:
    """Generates consecutive 1-s blocks; deterministic for a given seed."""

    def __init__(self, config: Optional[SyntheticConfig] = None):
        self.cfg = config or SyntheticConfig()
        self.fs = int(self.cfg.fs_hz)
        self.rng = np.random.default_rng(self.cfg.seed)
        self.sample = 0
        self.events: List[ArtifactEvent] = []
        self._pink_state = np.zeros(7)
        # 10 Hz resonator (pole radius r) driven by unit white noise.
        r, w = 0.995, 2 * math.pi * 10.0 / self.fs
        self._res_a = np.array([1.0, -2 * r * math.cos(w), r * r])
        self._res_b = np.array([1.0])
        self._res_zi = lfilter_zi(self._res_b, self._res_a) * 0.0
        # high-pass for EMG (simple 1st-difference cascade)
        self._emg_b = np.array([1.0, -2.0, 1.0]) / 4.0
        self._emg_a = np.array([1.0])
        self._pending_blinks: List[Tuple[int, float, int]] = []  # (start, amp, length)
        self._emg_until = -1
        self._loss_until = -1
        self._loss_drift = 0.0
        self._recent = np.zeros(self.fs)

    # ------------------------------------------------------------------ schedule
    def eyes_closed_at(self, t_s: float) -> bool:
        periods = self.cfg.eyes_closed_periods_s
        if periods is not None:
            return any(start <= t_s < end for start, end in periods)
        cycle = self.cfg.eyes_open_s + self.cfg.eyes_closed_s
        if cycle <= 0 or self.cfg.eyes_closed_s <= 0:
            return False
        return (t_s % cycle) >= self.cfg.eyes_open_s

    def _register(self, kind: str, start: int, end: int) -> None:
        # Merge with the previous event of the same kind when contiguous.
        for ev in reversed(self.events):
            if ev.kind == kind:
                if ev.end_sample == start:
                    ev.end_sample = end
                    return
                break
        self.events.append(ArtifactEvent(kind, start, end))

    # ------------------------------------------------------------------ pieces
    _PINK_POLES = (0.99886, 0.99332, 0.96900, 0.86650, 0.55000, -0.7616)
    _PINK_GAINS = (0.0555179, 0.0750759, 0.1538520, 0.3104856, 0.5329522, -0.0168980)

    def _pink(self, n: int) -> np.ndarray:
        """Paul Kellet's refined pink filter, vectorised with persistent state."""
        white = self.rng.standard_normal(n)
        out = white * 0.5362
        for k, (pole, gain) in enumerate(zip(self._PINK_POLES, self._PINK_GAINS)):
            y, zf = lfilter([gain], [1.0, -pole], white, zi=self._pink_state[k : k + 1])
            self._pink_state[k] = zf[0]
            out += y
        # b6 term: 0.115926 * x[n-1]
        prev = np.concatenate([[self._pink_state[6]], white[:-1]])
        out += prev * 0.115926
        self._pink_state[6] = white[-1]
        return out / 3.0  # ~unit std

    def _alpha(self, n: int) -> np.ndarray:
        drive = self.rng.standard_normal(n)
        y, self._res_zi = lfilter(self._res_b, self._res_a, drive, zi=self._res_zi)
        return y * 0.0176  # ~unit std for r = 0.995 at 512 Hz (empirical)

    # ------------------------------------------------------------------ block
    def next_second(self) -> SecondBlock:
        cfg, fs = self.cfg, self.fs
        s0 = self.sample
        t = (s0 + np.arange(fs)) / fs
        closed_mask = np.array([self.eyes_closed_at(float(x)) for x in t])

        signal = self._pink(fs) * cfg.background_std_counts
        alpha_amp = np.where(closed_mask, cfg.alpha_amp_closed_counts, cfg.alpha_amp_open_counts)
        signal += self._alpha(fs) * alpha_amp

        # eyes-closed ground truth
        idx = np.flatnonzero(closed_mask)
        if idx.size:
            self._register_runs("eyes_closed", s0, closed_mask)

        # blinks (eyes open only; onset drawn per sample-second Poisson)
        n_blinks = self.rng.poisson(cfg.blink_rate_per_min / 60.0)
        for _ in range(n_blinks):
            onset = s0 + int(self.rng.integers(0, fs))
            if self.eyes_closed_at(onset / fs):
                continue
            length = int(fs * self.rng.uniform(0.25, 0.4))
            amp = float(self.rng.uniform(*cfg.blink_amp_counts))
            self._pending_blinks.append((onset, amp, length))
            self.events.append(ArtifactEvent("blink", onset, onset + length))
        keep = []
        for onset, amp, length in self._pending_blinks:
            k = np.arange(length)
            shape = amp * 0.5 * (1 - np.cos(2 * np.pi * k / length))
            lo, hi = max(onset, s0), min(onset + length, s0 + fs)
            if lo < hi:
                signal[lo - s0 : hi - s0] += shape[lo - onset : hi - onset]
            if onset + length > s0 + fs:
                keep.append((onset, amp, length))
        self._pending_blinks = keep

        # EMG bursts
        if self._emg_until <= s0 and self.rng.random() < cfg.emg_burst_rate_per_min / 60.0:
            start = s0 + int(self.rng.integers(0, fs))
            self._emg_until = start + int(fs * self.rng.uniform(0.5, 2.0))
            self._emg_start = start
        if self._emg_until > s0:
            lo = max(getattr(self, "_emg_start", s0), s0)
            hi = min(self._emg_until, s0 + fs)
            if lo < hi:
                noise = lfilter(self._emg_b, self._emg_a, self.rng.standard_normal(hi - lo + 2))[2:]
                signal[lo - s0 : hi - s0] += noise / (np.std(noise) + 1e-9) * cfg.emg_std_counts
                self._register("emg", lo, hi)

        # contact loss
        if self._loss_until <= s0 and self.rng.random() < cfg.contact_loss_rate_per_min / 60.0:
            start = s0 + int(self.rng.integers(0, fs))
            self._loss_until = start + int(fs * self.rng.uniform(*cfg.contact_loss_duration_s))
            self._loss_start = start
            self._loss_drift = float(self.rng.choice([-1.0, 1.0]))
        poor_signal = 0
        if self._loss_until > s0:
            lo = max(getattr(self, "_loss_start", s0), s0)
            hi = min(self._loss_until, s0 + fs)
            if lo < hi:
                k = np.arange(lo, hi) - getattr(self, "_loss_start", s0)
                drift = self._loss_drift * np.minimum(1.0, k / (0.3 * fs)) * 2500.0
                signal[lo - s0 : hi - s0] = drift + self.rng.standard_normal(hi - lo) * 200.0
                self._register("contact_loss", lo, hi)
                poor_signal = 200

        raw = np.clip(np.round(signal), ASIC_MIN, ASIC_MAX).astype(np.int16)
        self._recent = raw.astype(float)
        bands = self.asic_bands(self._recent)
        self.sample += fs
        return SecondBlock(first_sample=s0, raw=raw, poor_signal=poor_signal, asic_bands=bands)

    def _register_runs(self, kind: str, s0: int, mask: np.ndarray) -> None:
        padded = np.concatenate([[False], mask, [False]])
        diff = np.diff(padded.astype(int))
        starts = np.flatnonzero(diff == 1)
        ends = np.flatnonzero(diff == -1)
        for a, b in zip(starts, ends):
            self._register(kind, s0 + int(a), s0 + int(b))

    def asic_bands(self, raw: np.ndarray) -> Dict[str, int]:
        """Band powers of one second of raw, guide band edges, uint24-clamped."""
        x = raw - np.mean(raw)
        spec = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2 / len(x)
        freqs = np.fft.rfftfreq(len(x), 1.0 / self.fs)
        out: Dict[str, int] = {}
        for name in ASIC_BAND_NAMES:
            lo, hi = ASIC_BAND_EDGES_HZ[name]
            sel = (freqs >= lo) & (freqs <= hi)
            power = float(spec[sel].sum()) * self.cfg.asic_scale
            out[name] = int(min(UINT24_MAX, max(0, round(power))))
        return out

    # ------------------------------------------------------------------ truth
    def truth_for_range(self, start_sample: int, end_sample: int) -> Dict[str, object]:
        """Ground truth summary for samples [start, end)."""
        span = max(1, end_sample - start_sample)
        frac = {"eyes_closed": 0, "emg": 0, "contact_loss": 0}
        blinks = 0
        for ev in self.events:
            overlap = min(ev.end_sample, end_sample) - max(ev.start_sample, start_sample)
            if ev.kind == "blink":
                if start_sample <= ev.start_sample < end_sample:
                    blinks += 1
            elif overlap > 0:
                frac[ev.kind] += overlap
        return {
            "eyes_closed_frac": round(frac["eyes_closed"] / span, 4),
            "emg_frac": round(frac["emg"] / span, 4),
            "contact_loss_frac": round(frac["contact_loss"] / span, 4),
            "blink_onsets": blinks,
        }


def events_as_records(events: Sequence[ArtifactEvent], fs_hz: int) -> List[Dict[str, object]]:
    return [
        {**ev.as_dict(), "start_s": ev.start_sample / fs_hz, "end_s": ev.end_sample / fs_hz}
        for ev in events
    ]
