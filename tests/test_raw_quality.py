"""Tests for src.raw_quality (raw Fp1 artifact detector).

Signals are synthetic (own injector in src.raw_quality); no personal data.
"""

import numpy as np
import pytest

from src import raw_quality as rq
from src.raw_quality import RawQualityConfig, assess_raw_window

FS = 512.0


def _window(kind="clean", seed=0, win_s=4.0):
    return rq.synth_window(kind, np.random.default_rng(seed), FS, win_s)


def _assess(w, **kw):
    return assess_raw_window(w["raw_counts"], FS, w["poor_signal"], w["esense"], **kw)


def test_clean_window_with_measured_poor_signal_is_ok():
    res = _assess(_window("clean", 1))
    assert res["quality_ok"] is True
    assert res["quality_status"] == "ok"
    assert res["reason"] == "ok" == res["quality_reason"]
    assert res["reasons"] == []
    assert res["contact_verified"] is True
    assert res["schema"] == rq.SCHEMA


@pytest.mark.parametrize("ps", [None, [], [None, float("nan")]])
def test_absent_poor_signal_is_unknown_never_ok(ps):
    w = _window("clean", 2)
    res = assess_raw_window(w["raw_counts"], FS, ps, w["esense"])
    assert res["quality_status"] == "unknown"
    assert res["reason"] == "unknown"
    assert res["quality_ok"] is False
    assert res["raw_checks_ok"] is True
    assert res["contact_verified"] is False
    assert res["poor_signal_available"] is False


def test_poor_signal_zero_differs_from_absent():
    w = _window("clean", 3)
    zero = assess_raw_window(w["raw_counts"], FS, [0, 0, 0, 0])
    absent = assess_raw_window(w["raw_counts"], FS, None)
    assert zero["quality_status"] == "ok"
    assert absent["quality_status"] == "unknown"


def test_poor_signal_200_is_off_head():
    w = _window("clean", 4)
    res = assess_raw_window(w["raw_counts"], FS, [0, 200, 0, 0])
    assert res["reason"] == "off_head"
    assert res["off_head_flag"] is True
    assert res["quality_ok"] is False


def test_poor_signal_fraction_rule_boundary():
    w = _window("clean", 5)
    at_limit = assess_raw_window(w["raw_counts"], FS, [0, 0, 26, 51])  # 50 % -> not > 50 %
    above = assess_raw_window(w["raw_counts"], FS, [0, 26, 51, 80])  # 75 %
    assert "poor_signal" not in at_limit["reasons"]
    assert above["reason"] == "poor_signal"
    assert above["poor_signal_max"] == 80
    assert above["poor_signal_nonzero_frac"] == pytest.approx(0.75)


def test_flat_signal_without_poor_signal_is_off_head():
    w = _window("flat_no_ps", 6)
    res = _assess(w)
    assert res["flat_flag"] is True
    assert res["reason"] == "off_head"
    assert res["quality_status"] == "rejected"


def test_clipping_plateau_detected_and_brief_touch_ignored():
    res = _assess(_window("clipping", 7))
    assert res["reason"] == "clipping"
    assert res["clip_frac"] > 0.01
    w = _window("clean", 8)
    x = w["raw_counts"].copy()
    x[100:110] = 2047  # 10 samples ~ 0.5 % of the window
    res2 = assess_raw_window(x, FS, w["poor_signal"])
    assert "clipping" not in res2["reasons"]


def test_out_of_range_values_count_as_clipped():
    w = _window("clean", 9)
    x = w["raw_counts"].astype(np.int32)
    x[:200] = 5000
    res = assess_raw_window(x, FS, [0] * 4)
    assert "clipping" in res["reasons"]


def test_single_blink_detected_but_not_rejected():
    res = _assess(_window("blink_single", 10))
    assert res["blink_count"] >= 1
    assert res["quality_ok"] is True


def test_blink_burst_rejected():
    hits = [_assess(_window("blink_burst", s))["reason"] == "blink" for s in range(20, 30)]
    assert sum(hits) >= 7


def test_strong_emg_rejected():
    rng = np.random.default_rng(11)
    from scipy import signal as sps

    w = _window("clean", 11)
    b, a = sps.butter(4, [20.0, 150.0], btype="bandpass", fs=FS)
    e = sps.lfilter(b, a, rng.normal(size=len(w["raw_counts"])))
    x = w["raw_counts"] + np.round(60.0 * e / e.std() / rq.UV_PER_COUNT)
    res = assess_raw_window(x, FS, [0] * 4)
    assert res["reason"] == "emg"
    assert res["emg_rel"] > RawQualityConfig().emg_rel_max


def test_esense_zero_flag_and_absence():
    w = _window("clean", 12)
    zero = assess_raw_window(w["raw_counts"], FS, [0] * 4, [{"attention": 0, "meditation": 0}] * 4)
    assert zero["reason"] == "esense_zero"
    none = assess_raw_window(w["raw_counts"], FS, [0] * 4, None)
    assert none["esense_available"] is False and none["esense_zero_flag"] is None
    partial = assess_raw_window(w["raw_counts"], FS, [0] * 4, [{"attention": 0, "meditation": 40}])
    assert "esense_zero" not in partial["reasons"]


def test_esense_zero_check_can_be_disabled():
    w = _window("clean", 12)
    cfg = RawQualityConfig(esense_zero_check=False)
    res = assess_raw_window(w["raw_counts"], FS, [0] * 4, [{"attention": 0, "meditation": 0}], config=cfg)
    assert res["quality_ok"] is True


def test_short_or_nonfinite_window_is_gap():
    assert assess_raw_window(np.zeros(100), FS, [0])["reason"] == "gap"
    assert assess_raw_window([], FS, [0])["reason"] == "gap"
    w = _window("clean", 13)
    x = w["raw_counts"].astype(float)
    x[50] = np.nan
    assert assess_raw_window(x, FS, [0] * 4)["reason"] == "gap"


def test_reason_priority_off_head_before_clipping():
    w = _window("clipping", 14)
    res = assess_raw_window(w["raw_counts"], FS, [200] * 4)
    assert res["reasons"][:2] == ["off_head", "clipping"]
    assert res["reason"] == "off_head"
    assert list(rq.REASON_PRIORITY).index("off_head") < list(rq.REASON_PRIORITY).index("blink")


@pytest.mark.parametrize("kind", rq.ARTIFACT_TYPES)
def test_c2_rule_quality_ok_iff_reason_ok(kind):
    res = _assess(_window(kind, 15))
    assert res["quality_ok"] == (res["reason"] == "ok")
    assert res["motion_flag"] is None  # not measurable here, never silently False


def test_function_is_pure():
    w = _window("blink_burst", 16)
    before = w["raw_counts"].copy()
    ps = list(w["poor_signal"])
    r1 = _assess(w)
    r2 = _assess(w)
    assert np.array_equal(before, w["raw_counts"])
    assert ps == w["poor_signal"]
    assert r1 == r2


def test_two_second_window_supported():
    res = _assess(_window("clean", 17, win_s=2.0))
    assert res["quality_ok"] is True
    assert res["duration_s"] == pytest.approx(2.0)


def test_uv_per_count_matches_neurosky_formula():
    assert rq.UV_PER_COUNT == pytest.approx(1.8 / 4096 / 2000 * 1e6)


def test_calibrate_emg_threshold_from_rest():
    rng = np.random.default_rng(18)
    rest = [rq.synth_window("clean", rng)["raw_counts"] for _ in range(20)]
    thr = rq.calibrate_emg_threshold(rest, FS)
    assert 0.0 < thr < 0.3
    assert np.isnan(rq.calibrate_emg_threshold([], FS))


def test_load_raw_quality_config(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("quality:\n  contact_quality_max_threshold: 50.0\n  raw:\n    emg_rel_max: 0.2\n    emg_band_hz: [25, 45]\n")
    cfg = rq.load_raw_quality_config(str(p))
    assert cfg.emg_rel_max == 0.2
    assert cfg.emg_band_hz == (25.0, 45.0) or cfg.emg_band_hz == (25, 45)
    assert rq.load_raw_quality_config(str(tmp_path / "missing.yaml")) == RawQualityConfig()


def test_repo_config_loads_and_legacy_loader_ignores_raw_section():
    from src.config_loader import load_config

    cfg = rq.load_raw_quality_config("config/config.yaml")
    assert isinstance(cfg, RawQualityConfig)
    app = load_config("config/config.yaml")
    assert app.quality.contact_quality_max_threshold == 50.0


def test_synthetic_validation_meets_floor():
    s = rq.run_synthetic_validation(n_per_type=40, seed=2)
    assert s["clean_false_rejection_frac"] <= 0.05
    by = {r["artifact"]: r for r in s["table"]}
    for kind in ("off_head_ps200", "flat_no_ps", "poor_signal", "clipping", "esense_zero"):
        assert by[kind]["sensitivity"] >= 0.95, kind
    assert by["blink_single"]["sensitivity"] >= 0.8
    for row in s["table"]:
        assert row["specificity"] >= 0.95, row["artifact"]
    md = rq.format_validation_markdown(s)
    assert "| injected artifact |" in md


def test_cli_prints_table(capsys):
    assert rq._main(["--validate", "--n", "5", "--seed", "3"]) == 0
    assert "sensitivity" in capsys.readouterr().out
