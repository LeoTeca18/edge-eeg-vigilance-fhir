"""ThinkGear acquisition sources behind one interface.

All three sources produce a ThinkGear BYTE stream that goes through the same
``ThinkGearParser`` and ``WindowAssembler``; only the origin of the bytes
changes:

    replay    -- 1 Hz BrainLink app export (CSV/XLSX) re-packed into VALID
                 ThinkGear packets (0x83 bands, 0x04/0x05 eSense). The exports
                 have no POOR_SIGNAL column, so no 0x02 row is ever emitted and
                 every window carries ``poor_signal = None`` with
                 ``poor_signal_status = "absent_in_source"`` -- never 0.
    synthetic -- 512 Hz RAW (0x80) + 1 Hz POOR_SIGNAL/ASIC packets from
                 ``SyntheticSignal`` with a ground truth of injected artefacts.
    serial    -- serial / Bluetooth SPP port (pyserial imported only here, on
                 first use), configurable baud, reconnection with backoff
                 1, 2, 4, 8 s (cap configurable) and ``segment_id`` increments.

Window format
-------------
Replay: one window per export row. Synthetic/serial: one window per 0x83
ASIC packet (~1 Hz); values from other non-RAW packets are merged into it
(INFERENCE, confidence high: the TGAM sends POOR_SIGNAL, ASIC power and
eSense together once per second; merging keeps the rate right either way). Keys follow the legacy
``StreamSimulator`` schema so the gateway, quality gate and FHIR builder keep
working, plus ThinkGear-specific keys.

FEATURE-SPACE INCOMPATIBILITY (deliberately not masked): the shipped
vigilance model was trained on COG-BCI multi-channel PSD features
(``src.predictor.EXPECTED_FEATURES``: frontal/central/posterior powers,
channel standard deviations, alpha trend, in V^2/Hz). A single frontal TGAM
channel only provides ASIC band powers in arbitrary units. ``raw_delta``,
``raw_theta``, ``raw_alpha`` (= low+high alpha), ``raw_beta`` (= low+high
beta), the ratios and ``total_band_power`` are filled FROM ASIC VALUES and
tagged ``feature_space = "tgam_asic_fp1"`` / ``feature_units =
"asic_arbitrary"``; every other model feature is ``None`` and listed in
``model_features_missing``. ``p_vigilance_drop`` is ``None``. The gateway
therefore does not run the COG-BCI model on these windows.
"""

from __future__ import annotations

import logging
import math
import re
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Deque, Dict, Generator, Iterator, List, Optional, Sequence, Union

import numpy as np
import pandas as pd

from src.acquisition_base import AcquisitionSource
from src.predictor import EXPECTED_FEATURES
from src.thinkgear.parser import (
    ASIC_BAND_NAMES,
    CODE_ASIC_EEG_POWER,
    CODE_ATTENTION,
    CODE_HEART_RATE,
    CODE_MEDITATION,
    CODE_POOR_SIGNAL,
    CODE_RAW,
    CODE_RR_INTERVAL,
    UINT24_MAX,
    Packet,
    ThinkGearParser,
    encode_packet,
    row_asic,
    row_attention,
    row_meditation,
    row_poor_signal,
    row_raw,
)
from src.thinkgear.synthetic import SyntheticConfig, SyntheticSignal, events_as_records

logger = logging.getLogger("ThinkGearSource")

WINDOW_SCHEMA = "brainpause.tg_window.v1"
FEATURE_SPACE = "tgam_asic_fp1"
FEATURE_UNITS = "asic_arbitrary"

# Model features that CAN be filled from ASIC bands (values in ASIC units).
ASIC_DERIVED_FEATURES = (
    "raw_delta",
    "raw_theta",
    "raw_alpha",
    "raw_beta",
    "alpha_theta_ratio",
    "theta_beta_ratio",
    "total_band_power",
)
MODEL_FEATURES_UNAVAILABLE = tuple(f for f in EXPECTED_FEATURES if f not in ASIC_DERIVED_FEATURES)


class _SegmentBreak:
    """Sentinel yielded by a byte source after a reconnection."""


SEGMENT_BREAK = _SegmentBreak()
ByteItem = Union[bytes, _SegmentBreak]


# ---------------------------------------------------------------------------
# Window assembly
# ---------------------------------------------------------------------------


class WindowAssembler:
    """Turns parsed packets into gateway windows.

    Raw samples get the C1a timestamp rule:
    ``t_mono_ns = t0_segment + round(idx_in_segment * 1e9 / fs_nominal_hz)``,
    where ``t0_segment`` is the host monotonic arrival time of the first sample
    of the segment (Bluetooth delivers bursts, so arrival != sampling instant).
    """

    def __init__(
        self,
        source_type: str,
        user_id: str,
        device_id: str,
        window_seconds: float = 2.0,
        fs_nominal_hz: int = 512,
        poor_signal_in_source: bool = True,
        clock_ns: Callable[[], int] = time.monotonic_ns,
        window_per_packet: bool = False,
    ):
        self.source_type = source_type
        self.user_id = user_id
        self.device_id = device_id
        self.fs = int(fs_nominal_hz)
        self.window_samples = max(1, int(round(window_seconds * self.fs)))
        self.poor_signal_in_source = poor_signal_in_source
        self.clock_ns = clock_ns
        # Replay: one packet per export row -> one window per non-RAW packet.
        # Live/synthetic: one window per 0x83 ASIC packet (~1 Hz); values from
        # other non-RAW packets (POOR_SIGNAL, eSense, HR, RR, or vendor
        # extended packets sent separately) are merged into the next window,
        # so separately-sent packets never double the window rate. If no 0x83
        # arrives for 2 s of RAW, a window is emitted anyway (bands None).
        self.window_per_packet = window_per_packet
        self._pending: Dict[str, Any] = {}
        self.window_id = 0
        self.segment_id = 0
        self.sample_idx = 0  # continuous since session start, never resets
        self._seg_idx = 0
        self._t0_seg_ns: Optional[int] = None
        self._raw: Deque[int] = deque(maxlen=self.window_samples)
        self._frame_samples = 0
        self._last_window_arrival_ns: Optional[int] = None
        self._extra: Dict[str, Any] = {}

    def new_segment(self) -> None:
        self.segment_id += 1
        self._seg_idx = 0
        self._t0_seg_ns = None
        self._raw.clear()
        self._frame_samples = 0
        self._last_window_arrival_ns = None
        self._extra = {}
        self._pending = {}

    def _sample_t_ns(self, seg_idx: int) -> Optional[int]:
        if self._t0_seg_ns is None:
            return None
        return self._t0_seg_ns + int(round(seg_idx * 1e9 / self.fs))

    def _add_raw(self, value: int, arrival: int) -> None:
        if self._t0_seg_ns is None:
            self._t0_seg_ns = arrival
        self._raw.append(value)
        self._seg_idx += 1
        self.sample_idx += 1
        self._frame_samples += 1

    def add_packet(self, packet: Packet) -> Optional[Dict[str, Any]]:
        arrival = self.clock_ns()
        values: Dict[str, Any] = {}
        for row in packet.rows:
            if row.name is None:
                continue
            if row.code == CODE_RAW:
                self._add_raw(row.value, arrival)
            else:
                values[row.name] = row.value
        if self.window_per_packet:
            if packet.is_raw_only:
                return None
            return self._emit(values, arrival)
        self._pending.update(values)
        if "asic_eeg_power" in values:
            frame, self._pending = self._pending, {}
            return self._emit(frame, arrival, trigger="asic")
        if self._frame_samples >= 2 * self.fs:
            frame, self._pending = self._pending, {}
            return self._emit(frame, arrival, trigger="raw_timeout")
        return None

    def _emit(self, values: Dict[str, Any], arrival_ns: int, trigger: str = "packet") -> Dict[str, Any]:
        bands = values.get("asic_eeg_power")
        poor = values.get("poor_signal")
        if poor is not None:
            poor_status = "received"
        elif not self.poor_signal_in_source:
            poor_status = "absent_in_source"
        else:
            poor_status = "not_received"

        raw = np.array(self._raw, dtype=np.int16) if self._raw else None
        n_raw = 0 if raw is None else int(raw.size)
        fs_measured = None
        if self._last_window_arrival_ns is not None and self._frame_samples:
            dt = (arrival_ns - self._last_window_arrival_ns) / 1e9
            if dt > 0:
                fs_measured = round(self._frame_samples / dt, 2)
        t_last = self._sample_t_ns(self._seg_idx - 1) if self._seg_idx else None

        window: Dict[str, Any] = {
            "source_schema": WINDOW_SCHEMA,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "user_id": self.user_id,
            "device_id": self.device_id,
            "window_id": self.window_id,
            "source_type": self.source_type,
            "frame_trigger": trigger,
            "feature_space": FEATURE_SPACE,
            "feature_units": FEATURE_UNITS,
            # --- legacy quality keys -------------------------------------
            # contact_quality carries POOR_SIGNAL (0..200, 200 = off skin);
            # None when the source has no POOR_SIGNAL (never coerced to 0).
            "contact_quality": None if poor is None else float(poor),
            "imu_motion": None,  # no IMU decoded (Pro gyro is undocumented)
            "blink_count": None,  # to be computed from raw_counts (quality module)
            "emg_power": None,  # to be computed from raw_counts (quality module)
            "p_vigilance_drop": None,  # no compatible model for this feature space
            # --- ThinkGear values (C1b names) --------------------------------
            "poor_signal": poor,
            "poor_signal_status": poor_status,
            "attention": values.get("attention"),
            "meditation": values.get("meditation"),
            "heart_rate_bpm": values.get("heart_rate"),
            "rr_ms": values.get("rr_interval_ms"),
            "segment_id": self.segment_id,
            "t_mono_ns": t_last if t_last is not None else arrival_ns,
            "t_arrival_mono_ns": arrival_ns,
            "sample_idx_end": self.sample_idx,  # exclusive
            "sample_idx_start": self.sample_idx - n_raw,
            "n_raw_samples": n_raw,
            "n_raw_samples_frame": self._frame_samples,
            "raw_fs_hz": self.fs,
            "fs_measured_hz": fs_measured,
            "raw_counts": raw,
        }
        for name in ASIC_BAND_NAMES:
            window[f"asic_{name}"] = None if bands is None else int(bands[name])

        # --- model-feature keys (explicitly None when unavailable) ----------
        for feature in EXPECTED_FEATURES:
            window.setdefault(feature, None)
        if bands is not None:
            alpha = bands["low_alpha"] + bands["high_alpha"]
            beta = bands["low_beta"] + bands["high_beta"]
            delta, theta = bands["delta"], bands["theta"]
            window.update(
                {
                    "raw_delta": float(delta),
                    "raw_theta": float(theta),
                    "raw_alpha": float(alpha),
                    "raw_beta": float(beta),
                    "alpha_theta_ratio": float(alpha / theta) if theta > 0 else None,
                    "theta_beta_ratio": float(theta / beta) if beta > 0 else None,
                    "total_band_power": float(delta + theta + alpha + beta),
                }
            )
        window["model_features_missing"] = [f for f in EXPECTED_FEATURES if window.get(f) is None]
        window.update(self._extra)

        self.window_id += 1
        self._frame_samples = 0
        self._last_window_arrival_ns = arrival_ns
        return window


# ---------------------------------------------------------------------------
# Base source
# ---------------------------------------------------------------------------


class ThinkGearSource(AcquisitionSource):
    """Common loop: bytes -> parser -> assembler -> windows."""

    source_type = "thinkgear"
    poor_signal_in_source = True
    window_per_packet = False

    def __init__(
        self,
        user_id: str = "user-01",
        device_id: str = "tgam-headband-01",
        window_seconds: float = 2.0,
        fs_nominal_hz: int = 512,
    ):
        self.user_id = user_id
        self.device_id = device_id
        self.window_seconds = window_seconds
        self.fs_nominal_hz = fs_nominal_hz
        self.parser = ThinkGearParser()
        self.events: List[Dict[str, Any]] = []  # C1c-like rows (reconnect, ...)
        self.assembler: Optional[WindowAssembler] = None

    # subclasses
    def _byte_stream(self) -> Iterator[ByteItem]:  # pragma: no cover - abstract
        raise NotImplementedError

    def _annotate(self, window: Dict[str, Any]) -> None:
        """Hook for subclasses (e.g. synthetic ground truth)."""

    def _log_event(self, event_type: str, value: Optional[float] = None, meta: Optional[str] = None) -> None:
        self.events.append(
            {
                "t_mono_ns": time.monotonic_ns(),
                "t_unix_ms": int(time.time() * 1000),
                "event_type": event_type,
                "value": value,
                "meta_json": meta,
            }
        )

    def stream_windows(self, max_windows: Optional[int] = None) -> Generator[Dict[str, Any], None, None]:
        self.assembler = WindowAssembler(
            source_type=self.source_type,
            user_id=self.user_id,
            device_id=self.device_id,
            window_seconds=self.window_seconds,
            fs_nominal_hz=self.fs_nominal_hz,
            poor_signal_in_source=self.poor_signal_in_source,
            window_per_packet=self.window_per_packet,
        )
        if max_windows is not None and max_windows <= 0:
            return
        produced = 0
        chunks = self._byte_stream()
        try:
            for item in chunks:
                if item is SEGMENT_BREAK:
                    self.parser.reset()
                    self.assembler.new_segment()
                    continue
                for packet in self.parser.feed(item):
                    window = self.assembler.add_packet(packet)
                    if window is None:
                        continue
                    window["parser_checksum_errors_total"] = self.parser.stats.checksum_errors
                    window["parser_unknown_codes_total"] = sum(self.parser.stats.unknown_codes.values())
                    self._annotate(window)
                    produced += 1
                    yield window
                    if max_windows is not None and produced >= max_windows:
                        return
        finally:
            chunks.close()


# ---------------------------------------------------------------------------
# (a) Replay of a BrainLink app export
# ---------------------------------------------------------------------------

# Default header aliases, normalised (lower-case, alphanumerics only). The real
# BrainLink export headers are NOT known yet (INFERENCE): extend via
# ``source.replay.column_aliases`` in config.yaml.
DEFAULT_EXPORT_ALIASES: Dict[str, List[str]] = {
    "delta": ["delta"],
    "theta": ["theta"],
    "low_alpha": ["lowalpha", "alphalow", "alpha1", "lalpha"],
    "high_alpha": ["highalpha", "alphahigh", "alpha2", "halpha"],
    "low_beta": ["lowbeta", "betalow", "beta1", "lbeta"],
    "high_beta": ["highbeta", "betahigh", "beta2", "hbeta"],
    "low_gamma": ["lowgamma", "gammalow", "gamma1", "lgamma"],
    "mid_gamma": ["midgamma", "middlegamma", "gammamid", "gamma2", "mgamma", "highgamma"],
    "attention": ["attention", "att"],
    "meditation": ["meditation", "med", "relaxation", "relax"],
    # Empty on purpose: exports have no POOR_SIGNAL. Configure an alias only if
    # a real export turns out to contain one.
    "poor_signal": [],
    "timestamp": ["timestamp", "time", "datetime", "date", "recordtime"],
}


def _norm(name: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def resolve_export_columns(
    columns: Sequence[Any], extra_aliases: Optional[Dict[str, List[str]]] = None
) -> Dict[str, Optional[Any]]:
    """Maps logical fields to actual column names (``None`` if absent)."""
    by_norm: Dict[str, Any] = {}
    for col in columns:
        by_norm.setdefault(_norm(col), col)
    mapping: Dict[str, Optional[Any]] = {}
    for field, defaults in DEFAULT_EXPORT_ALIASES.items():
        candidates = list((extra_aliases or {}).get(field, [])) + defaults
        mapping[field] = next((by_norm[_norm(a)] for a in candidates if _norm(a) in by_norm), None)
    return mapping


class ExportReplaySource(ThinkGearSource):
    """Replays a 1 Hz BrainLink export as valid ThinkGear packets."""

    source_type = "replay"
    poor_signal_in_source = False  # no 0x02 row is ever emitted from an export
    window_per_packet = True  # one packet per export row

    def __init__(
        self,
        input_file: str,
        column_aliases: Optional[Dict[str, List[str]]] = None,
        sample_interval_seconds: float = 1.0,
        speed: float = 1.0,
        loop: bool = True,
        sleep_fn: Callable[[float], None] = time.sleep,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        self.input_file = input_file
        self.sample_interval_seconds = sample_interval_seconds
        self.speed = speed
        self.loop = loop
        self.sleep_fn = sleep_fn
        self.df = self._read(input_file)
        self.column_map = resolve_export_columns(self.df.columns, column_aliases)
        if self.column_map.get("poor_signal") is not None:
            self.poor_signal_in_source = True
        band_cols = [self.column_map[b] for b in ASIC_BAND_NAMES]
        if all(c is None for c in band_cols):
            raise ValueError(
                f"No ASIC band column recognised in {input_file!r}. Columns found: "
                f"{list(self.df.columns)}. Add aliases under source.replay.column_aliases."
            )
        self.missing_fields = [k for k, v in self.column_map.items() if v is None]
        self.rows_without_bands = 0
        self.values_clamped = 0
        self.intervals_s = self._intervals()

    @staticmethod
    def _read(path: str) -> pd.DataFrame:
        file_path = Path(path)
        if not file_path.exists():
            raise FileNotFoundError(path)
        suffix = file_path.suffix.lower()
        if suffix in (".xlsx", ".xls"):
            return pd.read_excel(file_path)
        if suffix == ".csv":
            return pd.read_csv(file_path, sep=None, engine="python")  # sniff , or ;
        raise ValueError(f"Unsupported export format: {suffix}")

    def _intervals(self) -> List[float]:
        """Per-row delay before the NEXT row (original rhythm when available)."""
        n = len(self.df)
        default = [self.sample_interval_seconds] * n
        col = self.column_map.get("timestamp")
        if col is None or n < 2:
            return default
        try:
            ts = pd.to_datetime(self.df[col], errors="coerce")
        except (TypeError, ValueError):
            return default
        if ts.isna().mean() > 0.1:
            return default
        diffs = ts.diff().dt.total_seconds().shift(-1).tolist()
        out = []
        for d in diffs:
            if d is None or (isinstance(d, float) and math.isnan(d)) or d < 0 or d > 10:
                out.append(self.sample_interval_seconds)
            else:
                out.append(float(d))
        return out

    def _int_or_none(self, row: pd.Series, field: str, low: int, high: int) -> Optional[int]:
        col = self.column_map.get(field)
        if col is None:
            return None
        value = pd.to_numeric(row[col], errors="coerce")
        if pd.isna(value):
            return None
        value = int(round(float(value)))
        if value < low or value > high:
            self.values_clamped += 1
            value = max(low, min(high, value))
        return value

    def row_to_packet(self, row: pd.Series) -> bytes:
        rows: List[bytes] = []
        poor = self._int_or_none(row, "poor_signal", 0, 255)
        if poor is not None:
            rows.append(row_poor_signal(poor))
        bands = [self._int_or_none(row, b, 0, UINT24_MAX) for b in ASIC_BAND_NAMES]
        if all(v is not None for v in bands):
            rows.append(row_asic(bands))  # type: ignore[arg-type]
        else:
            self.rows_without_bands += 1  # 0x83 is all-or-nothing: omit it
        att = self._int_or_none(row, "attention", 0, 100)
        if att is not None:
            rows.append(row_attention(att))
        med = self._int_or_none(row, "meditation", 0, 100)
        if med is not None:
            rows.append(row_meditation(med))
        return encode_packet(rows)

    def _byte_stream(self) -> Iterator[ByteItem]:
        while True:
            for i, (_, row) in enumerate(self.df.iterrows()):
                yield self.row_to_packet(row)
                if self.speed > 0:
                    self.sleep_fn(self.intervals_s[i] / self.speed)
            if not self.loop:
                return


# ---------------------------------------------------------------------------
# (b) Synthetic 512 Hz stream with ground truth
# ---------------------------------------------------------------------------


class SyntheticThinkGearSource(ThinkGearSource):
    """Synthetic RAW + POOR_SIGNAL + ASIC stream; see ``synthetic.py``.

    ``ground_truth_events`` lists every injected artefact (sample indices are
    the continuous ``sample_idx`` of the windows); each window also gets an
    ``artifact_truth`` summary over its raw span. These keys exist only to
    score the quality filter and must never be used as filter input.
    """

    source_type = "synthetic"

    def __init__(
        self,
        config: Optional[SyntheticConfig] = None,
        speed: float = 1.0,
        chunk_bytes: Sequence[int] = (1, 300),
        sleep_fn: Callable[[float], None] = time.sleep,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        cfg = config or SyntheticConfig()
        cfg.fs_hz = self.fs_nominal_hz
        self.signal = SyntheticSignal(cfg)
        self.speed = speed
        self.chunk_bytes = chunk_bytes
        self.sleep_fn = sleep_fn
        self._chunk_rng = np.random.default_rng(cfg.seed + 1)

    @property
    def ground_truth_events(self) -> List[Dict[str, object]]:
        return events_as_records(self.signal.events, self.signal.fs)

    def ground_truth_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.ground_truth_events)

    def _annotate(self, window: Dict[str, Any]) -> None:
        window["artifact_truth"] = self.signal.truth_for_range(
            window["sample_idx_start"], window["sample_idx_end"]
        )

    def _second_bytes(self) -> bytes:
        block = self.signal.next_second()
        out = bytearray()
        for value in block.raw:
            out += encode_packet(row_raw(int(value)))
        out += encode_packet([row_poor_signal(block.poor_signal), row_asic(block.asic_bands)])
        return bytes(out)

    def _byte_stream(self) -> Iterator[ByteItem]:
        lo, hi = self.chunk_bytes
        while True:
            data = self._second_bytes()
            pos = 0
            while pos < len(data):  # emulate Bluetooth bursts of arbitrary size
                size = int(self._chunk_rng.integers(lo, hi + 1))
                yield data[pos : pos + size]
                pos += size
            if self.speed > 0:
                self.sleep_fn(1.0 / self.speed)


# ---------------------------------------------------------------------------
# (c) Serial / Bluetooth SPP
# ---------------------------------------------------------------------------


class SerialThinkGearSource(ThinkGearSource):
    """Live headband on a serial port (Bluetooth classic SPP virtual port).

    pyserial is imported lazily on first open, so the rest of the pipeline
    does not depend on it. Any ``OSError`` (``serial.SerialException`` is a
    subclass) or a stall longer than ``stall_timeout_seconds`` closes the
    port, logs a ``reconnect`` event, waits with exponential backoff
    (1, 2, 4, 8 s, capped) and starts a new ``segment_id``.
    """

    source_type = "serial"

    def __init__(
        self,
        port: str,
        baudrate: int = 57600,
        read_timeout_seconds: float = 0.2,
        stall_timeout_seconds: float = 5.0,
        backoff_initial_seconds: float = 1.0,
        backoff_max_seconds: float = 8.0,
        max_reconnects: Optional[int] = None,
        serial_factory: Optional[Callable[..., Any]] = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock_s: Callable[[], float] = time.monotonic,
        read_size: int = 1024,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        if not port:
            raise ValueError("source.serial.port is required for type 'serial'")
        self.port = port
        self.baudrate = int(baudrate)
        self.read_timeout_seconds = read_timeout_seconds
        self.stall_timeout_seconds = stall_timeout_seconds
        self.backoff_initial_seconds = backoff_initial_seconds
        self.backoff_max_seconds = backoff_max_seconds
        self.max_reconnects = max_reconnects
        self.serial_factory = serial_factory
        self.sleep_fn = sleep_fn
        self.clock_s = clock_s
        self.read_size = read_size
        self.reconnects = 0

    def _open(self) -> Any:
        factory = self.serial_factory
        if factory is None:
            import serial  # pyserial; lazy import on purpose

            factory = serial.Serial
        return factory(port=self.port, baudrate=self.baudrate, timeout=self.read_timeout_seconds)

    def _backoff(self, attempt: int) -> float:
        return min(self.backoff_max_seconds, self.backoff_initial_seconds * (2 ** max(0, attempt - 1)))

    def _byte_stream(self) -> Iterator[ByteItem]:
        attempt = 0
        first = True
        while True:
            conn = None
            try:
                conn = self._open()
                logger.info("Serial port %s open at %d baud", self.port, self.baudrate)
                if not first:
                    yield SEGMENT_BREAK
                first = False
                last_data = self.clock_s()
                while True:
                    data = conn.read(self.read_size)
                    if data:
                        attempt = 0  # backoff resets only once bytes flow again
                        last_data = self.clock_s()
                        yield bytes(data)
                    elif self.clock_s() - last_data > self.stall_timeout_seconds:
                        raise TimeoutError(f"no bytes for {self.stall_timeout_seconds} s")
            except (OSError, TimeoutError) as error:  # SerialException subclasses OSError
                attempt += 1
                self.reconnects += 1
                delay = self._backoff(attempt)
                logger.warning("Serial link lost (%s); reconnecting in %.1f s", error, delay)
                self._log_event("reconnect", value=delay, meta=f'{{"error": "{type(error).__name__}"}}')
                if self.max_reconnects is not None and self.reconnects > self.max_reconnects:
                    logger.error("Giving up after %d reconnection attempts", self.reconnects - 1)
                    return
                self.sleep_fn(delay)
            finally:
                if conn is not None:
                    try:
                        conn.close()
                    except Exception:  # noqa: BLE001 - closing a dead port must not raise
                        pass


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def build_thinkgear_source(
    source_cfg: Any,
    user_id: str,
    device_id: str,
    input_file: Optional[str] = None,
    port: Optional[str] = None,
    baudrate: Optional[int] = None,
) -> ThinkGearSource:
    """Builds the source selected by ``source_cfg.type`` (a ``SourceConfig``)."""
    common = dict(
        user_id=user_id,
        device_id=device_id,
        window_seconds=source_cfg.window_seconds,
        fs_nominal_hz=source_cfg.fs_nominal_hz,
    )
    kind = source_cfg.type
    if kind == "replay":
        rc = source_cfg.replay
        path = input_file or rc.input_file
        if not path:
            raise ValueError("source.replay.input_file is required for type 'replay'")
        return ExportReplaySource(
            input_file=path,
            column_aliases=rc.column_aliases,
            sample_interval_seconds=rc.sample_interval_seconds,
            speed=rc.speed,
            loop=rc.loop,
            **common,
        )
    if kind == "synthetic":
        sc = source_cfg.synthetic
        cfg = SyntheticConfig(
            seed=sc.seed,
            eyes_open_s=sc.eyes_open_s,
            eyes_closed_s=sc.eyes_closed_s,
            blink_rate_per_min=sc.blink_rate_per_min,
            emg_burst_rate_per_min=sc.emg_burst_rate_per_min,
            contact_loss_rate_per_min=sc.contact_loss_rate_per_min,
            eyes_closed_periods_s=sc.eyes_closed_periods_s,
        )
        return SyntheticThinkGearSource(config=cfg, speed=sc.speed, **common)
    if kind == "serial":
        sc = source_cfg.serial
        return SerialThinkGearSource(
            port=port or sc.port,
            baudrate=baudrate or sc.baudrate,
            read_timeout_seconds=sc.read_timeout_seconds,
            stall_timeout_seconds=sc.stall_timeout_seconds,
            backoff_initial_seconds=sc.backoff_initial_seconds,
            backoff_max_seconds=sc.backoff_max_seconds,
            **common,
        )
    raise ValueError(f"Not a ThinkGear source type: {kind!r}")
