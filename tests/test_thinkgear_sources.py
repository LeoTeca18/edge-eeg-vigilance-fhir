"""Tests for the ThinkGear acquisition sources (src/thinkgear/sources.py)."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.predictor import EXPECTED_FEATURES
from src.thinkgear.config import SourceConfig, load_source_config
from src.thinkgear.parser import ASIC_BAND_NAMES, ThinkGearParser, encode_packet, row_asic, row_poor_signal, row_raw
from src.thinkgear.sources import (
    MODEL_FEATURES_UNAVAILABLE,
    ExportReplaySource,
    SerialThinkGearSource,
    SyntheticThinkGearSource,
    build_thinkgear_source,
    resolve_export_columns,
)
from src.thinkgear.synthetic import SyntheticConfig

REPO_ROOT = Path(__file__).resolve().parent.parent

# Header spellings are a guess at what the BrainLink app exports (unknown).
EXPORT_HEADERS = {
    "delta": "Delta",
    "theta": "Theta",
    "low_alpha": "Low Alpha",
    "high_alpha": "High Alpha",
    "low_beta": "Low Beta",
    "high_beta": "High Beta",
    "low_gamma": "Low Gamma",
    "mid_gamma": "Middle Gamma",
}


def _synthetic_export(n=6, seed=0, with_time=True):
    """Synthetic stand-in for a 1 Hz BrainLink export (no real data)."""
    rng = np.random.default_rng(seed)
    data = {}
    if with_time:
        data["Time"] = pd.date_range("2026-11-28 10:00:00", periods=n, freq="1s").astype(str)
    for name in ASIC_BAND_NAMES:
        data[EXPORT_HEADERS[name]] = rng.integers(1_000, 900_000, n)
    data["Attention"] = rng.integers(0, 101, n)
    data["Meditation"] = rng.integers(0, 101, n)
    return pd.DataFrame(data)


# --------------------------------------------------------------------------- replay


def test_replay_csv_emits_valid_packets_and_absent_poor_signal(tmp_path):
    df = _synthetic_export()
    path = tmp_path / "export.csv"
    df.to_csv(path, index=False)
    source = ExportReplaySource(str(path), speed=0, loop=False)
    windows = list(source.stream_windows())

    assert len(windows) == len(df)
    assert source.parser.stats.packets_ok == len(df)
    assert source.parser.stats.checksum_errors == 0
    for row, window in zip(df.itertuples(index=False), windows):
        assert window["asic_delta"] == row.Delta
        assert window["asic_mid_gamma"] == getattr(row, "_8")  # "Middle Gamma"
        assert window["attention"] == row.Attention
        assert window["meditation"] == row.Meditation
        # POOR_SIGNAL does not exist in exports: absent (None), never 0.
        assert window["poor_signal"] is None
        assert window["contact_quality"] is None
        assert window["poor_signal_status"] == "absent_in_source"
        assert window["raw_counts"] is None and window["n_raw_samples"] == 0
        assert window["source_type"] == "replay"
    # every packet re-parses with no 0x02 row
    for _, row in df.iterrows():
        packet = ThinkGearParser().feed(source.row_to_packet(row))[0]
        assert "poor_signal" not in packet.values()


def test_replay_windows_declare_feature_space_incompatibility(tmp_path):
    path = tmp_path / "export.csv"
    _synthetic_export(n=2).to_csv(path, index=False)
    window = next(ExportReplaySource(str(path), speed=0, loop=False).stream_windows())
    assert window["feature_space"] == "tgam_asic_fp1"
    assert window["feature_units"] == "asic_arbitrary"
    assert window["p_vigilance_drop"] is None
    assert window["raw_alpha"] == window["asic_low_alpha"] + window["asic_high_alpha"]
    assert window["alpha_theta_ratio"] == pytest.approx(window["raw_alpha"] / window["raw_theta"])
    assert set(window["model_features_missing"]) == set(MODEL_FEATURES_UNAVAILABLE)
    for feature in EXPECTED_FEATURES:
        assert feature in window  # key present; None when unavailable


def test_replay_xlsx_and_original_rhythm(tmp_path):
    df = _synthetic_export(n=4)
    df["Time"] = pd.to_datetime(["2026-11-28 10:00:00", "2026-11-28 10:00:01", "2026-11-28 10:00:03", "2026-11-28 10:00:04"])
    path = tmp_path / "export.xlsx"
    df.to_excel(path, index=False)
    sleeps = []
    source = ExportReplaySource(str(path), speed=2.0, loop=False, sleep_fn=sleeps.append)
    windows = list(source.stream_windows())
    assert len(windows) == 4
    assert sleeps == [0.5, 1.0, 0.5, 0.5]  # gaps 1, 2, 1 s at 2x; last row uses default


def test_replay_missing_band_omits_0x83_but_still_emits_window(tmp_path):
    df = _synthetic_export(n=3)
    df.loc[1, "Theta"] = np.nan
    path = tmp_path / "export.csv"
    df.to_csv(path, index=False)
    source = ExportReplaySource(str(path), speed=0, loop=False)
    windows = list(source.stream_windows())
    assert len(windows) == 3
    assert windows[1]["asic_theta"] is None and windows[1]["raw_alpha"] is None
    assert windows[1]["attention"] is not None
    assert source.rows_without_bands == 1


def test_replay_custom_aliases_clamping_and_loop(tmp_path):
    df = pd.DataFrame({name: [5, 6] for name in [f"band_{i}" for i in range(8)]})
    df["band_0"] = [20_000_000, 1]  # > uint24 -> clamped
    df["Foco"] = [150, 10]  # attention > 100 -> clamped
    path = tmp_path / "export.csv"
    df.to_csv(path, index=False)
    aliases = {name: [f"band_{i}"] for i, name in enumerate(ASIC_BAND_NAMES)}
    aliases["attention"] = ["foco"]
    source = ExportReplaySource(str(path), column_aliases=aliases, speed=0, loop=True)
    windows = list(source.stream_windows(max_windows=5))
    assert len(windows) == 5
    assert windows[0]["asic_delta"] == 0xFFFFFF
    assert windows[0]["attention"] == 100
    assert windows[2]["asic_delta"] == 0xFFFFFF  # looped
    assert source.values_clamped >= 2
    assert [w["window_id"] for w in windows] == [0, 1, 2, 3, 4]


def test_replay_without_band_columns_fails_loudly(tmp_path):
    path = tmp_path / "export.csv"
    pd.DataFrame({"foo": [1], "bar": [2]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="No ASIC band column"):
        ExportReplaySource(str(path), speed=0)


def test_resolve_export_columns_is_case_and_punctuation_insensitive():
    mapping = resolve_export_columns(["LOW-ALPHA", "high_alpha", "Delta ", "attention"])
    assert mapping["low_alpha"] == "LOW-ALPHA"
    assert mapping["high_alpha"] == "high_alpha"
    assert mapping["delta"] == "Delta "
    assert mapping["poor_signal"] is None


# --------------------------------------------------------------------------- synthetic


def _synthetic_windows(n, **cfg):
    source = SyntheticThinkGearSource(config=SyntheticConfig(**cfg), speed=0)
    return source, list(source.stream_windows(max_windows=n))


def test_synthetic_stream_structure():
    source, windows = _synthetic_windows(10)
    assert source.parser.stats.checksum_errors == 0
    assert source.parser.stats.packets_ok == 10 * 513
    assert [w["n_raw_samples_frame"] for w in windows] == [512] * 10
    assert windows[0]["n_raw_samples"] == 512
    assert all(w["n_raw_samples"] == 1024 for w in windows[1:])  # 2 s window
    assert windows[-1]["sample_idx_end"] == 10 * 512
    assert windows[0]["raw_counts"].dtype == np.int16
    assert all(-2048 <= w["raw_counts"].min() and w["raw_counts"].max() <= 2047 for w in windows)
    assert all(w["poor_signal_status"] == "received" for w in windows)
    assert all(w["asic_delta"] is not None for w in windows)
    # C1a timestamp rule: last sample at t0 + (idx_in_segment) * 1e9 / 512
    t0 = windows[0]["t_mono_ns"] - round(511 * 1e9 / 512)
    assert windows[3]["t_mono_ns"] == t0 + round((4 * 512 - 1) * 1e9 / 512)


def test_synthetic_alpha_rises_with_eyes_closed_and_truth_matches():
    _, windows = _synthetic_windows(
        60, eyes_closed_periods_s=[(20.0, 40.0)], blink_rate_per_min=0,
        emg_burst_rate_per_min=0, contact_loss_rate_per_min=0,
    )
    closed = [w for w in windows if w["artifact_truth"]["eyes_closed_frac"] == 1.0]
    opened = [w for w in windows if w["artifact_truth"]["eyes_closed_frac"] == 0.0]
    assert len(closed) >= 15 and len(opened) >= 30
    ratio_closed = np.median([w["alpha_theta_ratio"] for w in closed])
    ratio_open = np.median([w["alpha_theta_ratio"] for w in opened])
    assert ratio_closed > 3 * ratio_open


def test_synthetic_ground_truth_artefacts():
    source, windows = _synthetic_windows(
        180, blink_rate_per_min=20, emg_burst_rate_per_min=6, contact_loss_rate_per_min=3, seed=11,
    )
    kinds = {e["kind"] for e in source.ground_truth_events}
    assert {"blink", "emg", "contact_loss", "eyes_closed"} <= kinds
    frame = source.ground_truth_frame()
    assert {"kind", "start_sample", "end_sample", "start_s", "end_s"} <= set(frame.columns)

    # POOR_SIGNAL = 200 exactly on frames overlapping a contact loss
    for w in windows:
        last_second = source.signal.truth_for_range(w["sample_idx_end"] - 512, w["sample_idx_end"])
        assert (w["poor_signal"] == 200) == (last_second["contact_loss_frac"] > 0)
        assert w["poor_signal"] in (0, 200)

    # blinks are large slow positive deflections in the raw
    raw = np.concatenate([w["raw_counts"][-w["n_raw_samples_frame"]:] for w in windows]).astype(float)
    loss = np.zeros(raw.size, bool)
    for e in source.ground_truth_events:
        if e["kind"] == "contact_loss":
            loss[e["start_sample"]:e["end_sample"]] = True
    blinks = [e for e in source.ground_truth_events if e["kind"] == "blink"]
    clean_blinks = [e for e in blinks if not loss[e["start_sample"]:e["end_sample"]].any()]
    assert clean_blinks
    peaks = [raw[e["start_sample"]:e["end_sample"]].max() for e in clean_blinks]
    assert np.median(peaks) > 4 * np.std(raw[~loss])

    # EMG raises high-frequency content
    emg = [e for e in source.ground_truth_events if e["kind"] == "emg"]
    e = emg[0]
    seg = raw[e["start_sample"]:e["end_sample"]]
    hf = np.mean(np.abs(np.diff(seg)))
    baseline = np.mean(np.abs(np.diff(raw[~loss])))
    assert hf > 2 * baseline


def test_synthetic_is_deterministic_for_a_seed():
    _, a = _synthetic_windows(5, seed=3)
    _, b = _synthetic_windows(5, seed=3)
    assert all(np.array_equal(x["raw_counts"], y["raw_counts"]) for x, y in zip(a, b))
    assert [x["asic_theta"] for x in a] == [y["asic_theta"] for y in b]


# --------------------------------------------------------------------------- serial


class FakeSerial:
    """Fake pyserial port: serves scripted chunks; an Exception item is raised."""

    def __init__(self, script, opened):
        self.script = list(script)
        self.closed = False
        opened.append(self)

    def read(self, size):
        if not self.script:
            return b""
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def close(self):
        self.closed = True


def _second(poor=0, raw_value=10):
    data = b"".join(encode_packet(row_raw(raw_value)) for _ in range(512))
    return data + encode_packet([row_poor_signal(poor), row_asic([100] * 8)])


def test_serial_reconnects_with_backoff_and_new_segment():
    opened, calls = [], []
    scripts = [
        [_second()[:700], _second()[700:], OSError("device reports readiness to read but returned no data")],
        [OSError("port vanished")],
        [_second(poor=200)[:5000], _second(poor=200)[5000:]],
    ]

    def factory(**kwargs):
        calls.append(kwargs)
        if len(calls) == 2:
            raise OSError("could not open port")  # first reconnection attempt fails
        return FakeSerial(scripts.pop(0), opened)

    sleeps = []
    source = SerialThinkGearSource(
        port="/dev/fake0", baudrate=115200, serial_factory=factory, sleep_fn=sleeps.append,
    )
    windows = list(source.stream_windows(max_windows=2))
    assert [w["segment_id"] for w in windows] == [0, 2]
    assert [w["poor_signal"] for w in windows] == [0, 200]
    assert windows[1]["n_raw_samples"] == 512  # buffer cleared on new segment
    assert sleeps == [1.0, 2.0, 4.0]  # three failures in a row: read, open, read
    assert [e["event_type"] for e in source.events] == ["reconnect"] * 3
    assert all(c["baudrate"] == 115200 and c["port"] == "/dev/fake0" for c in calls)
    assert all(port.closed for port in opened[:-1])


def test_serial_backoff_is_capped():
    source = SerialThinkGearSource(port="x", serial_factory=lambda **k: None)
    assert [source._backoff(i) for i in range(1, 7)] == [1.0, 2.0, 4.0, 8.0, 8.0, 8.0]


def test_serial_stall_is_treated_as_disconnection():
    now = [0.0]

    def clock():
        now[0] += 1.0
        return now[0]

    opened = []
    script = iter([[b""] * 10, [_second()]])
    source = SerialThinkGearSource(
        port="x", serial_factory=lambda **k: FakeSerial(next(script), opened),
        sleep_fn=lambda s: None, clock_s=clock, stall_timeout_seconds=3.0,
    )
    windows = list(source.stream_windows(max_windows=1))
    assert source.reconnects == 1
    assert windows[0]["segment_id"] == 1


def test_serial_gives_up_after_max_reconnects():
    def factory(**kwargs):
        raise OSError("no such device")

    source = SerialThinkGearSource(port="x", serial_factory=factory, sleep_fn=lambda s: None, max_reconnects=3)
    assert list(source.stream_windows()) == []
    assert source.reconnects == 4


def test_serial_requires_a_port():
    with pytest.raises(ValueError):
        SerialThinkGearSource(port=None)


def test_pyserial_is_imported_lazily():
    code = "import sys; import src.thinkgear.sources, src.gateway_main; print('serial' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


# --------------------------------------------------------------------------- config / factory


def test_load_source_config_defaults_and_yaml(tmp_path):
    assert load_source_config(str(tmp_path / "missing.yaml")).type == "csv_features"
    repo_cfg = load_source_config(str(REPO_ROOT / "config" / "config.yaml"))
    assert repo_cfg.type == "csv_features"
    assert repo_cfg.serial.baudrate == 57600
    path = tmp_path / "c.yaml"
    path.write_text("source:\n  type: serial\n  serial:\n    port: /dev/rfcomm0\n    baudrate: 115200\n")
    cfg = load_source_config(str(path))
    assert (cfg.type, cfg.serial.port, cfg.serial.baudrate) == ("serial", "/dev/rfcomm0", 115200)


def test_build_thinkgear_source_factory(tmp_path):
    csv = tmp_path / "e.csv"
    _synthetic_export(n=2).to_csv(csv, index=False)
    cfg = SourceConfig(type="replay")
    assert isinstance(build_thinkgear_source(cfg, "u", "d", input_file=str(csv)), ExportReplaySource)
    assert isinstance(build_thinkgear_source(SourceConfig(type="synthetic"), "u", "d"), SyntheticThinkGearSource)
    serial_src = build_thinkgear_source(SourceConfig(type="serial"), "u", "d", port="COM5", baudrate=115200)
    assert (serial_src.port, serial_src.baudrate) == ("COM5", 115200)
    with pytest.raises(ValueError):
        build_thinkgear_source(SourceConfig(type="replay"), "u", "d")


# --------------------------------------------------------------------------- assembler framing


def _assemble(stream, **kwargs):
    from src.thinkgear.sources import WindowAssembler

    assembler = WindowAssembler("serial", "u", "d", **kwargs)
    parser = ThinkGearParser()
    windows = []
    for packet in parser.feed(stream):
        window = assembler.add_packet(packet)
        if window is not None:
            windows.append(window)
    return windows, parser


def test_separately_sent_packets_do_not_double_the_window_rate():
    from src.thinkgear.parser import encode_row, row_attention

    second = b"".join(encode_packet(row_raw(1)) for _ in range(512))
    second += encode_packet(row_poor_signal(26))  # sent alone
    second += encode_packet(encode_row(0xB5, bytes(6), excode_level=1))  # vendor extended packet
    second += encode_packet(row_attention(61))
    second += encode_packet(row_asic([9] * 8))
    windows, parser = _assemble(second * 3)
    assert len(windows) == 3
    assert all(w["poor_signal"] == 26 and w["attention"] == 61 for w in windows)
    assert all(w["frame_trigger"] == "asic" for w in windows)
    assert parser.stats.unknown_codes[(1, 0xB5)] == 3


def test_raw_without_asic_still_produces_windows():
    stream = b"".join(encode_packet(row_raw(2)) for _ in range(512 * 5))
    windows, _ = _assemble(stream)
    assert len(windows) == 2  # one per 2 s of raw
    assert all(w["frame_trigger"] == "raw_timeout" and w["asic_delta"] is None for w in windows)
    assert all(w["poor_signal"] is None and w["poor_signal_status"] == "not_received" for w in windows)
