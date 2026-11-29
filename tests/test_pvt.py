"""Tests for tools/pvt.py: timing logic is exercised with a fake clock (no UI)."""

import csv
import json
import random
from collections import Counter

import pytest

from tools.pvt import (
    CSV_COLUMNS, NS_PER_MS, NS_PER_S, EventWriter, FakeClock, PVTConfig, PVTEngine,
    SimulatedUI, build_plan, main, run_session, summarize,
)


def make_engine(**overrides):
    clock = FakeClock()
    cfg = PVTConfig(**{"seed": 123, **overrides})
    return PVTEngine(cfg, clock=clock, session_id="P99_S100_20261130"), clock


def wait_for_stimulus(engine, clock, step_ms=1.0, limit_s=60):
    for _ in range(int(limit_s * 1000 / step_ms)):
        out = engine.tick()
        if any(e["event_type"] == "pvt_stimulus" for e in out):
            return out
        if engine.done:
            return out
        clock.advance_ms(step_ms)
    raise AssertionError("no stimulus")


def test_rt_matches_internal_clock_within_1ms():
    engine, clock = make_engine()
    engine.start()
    for target in (101.0, 250.5, 333.333, 499.999, 500.0, 1234.567):
        wait_for_stimulus(engine, clock)
        onset = engine.onset_mono_ns
        clock.advance_ns(round(target * NS_PER_MS))
        (resp,) = [e for e in engine.press() if e["event_type"] == "pvt_response"]
        assert abs(resp["rt_ms"] - target) < 1.0
        assert resp["rt_ms"] == pytest.approx((resp["t_mono_ns"] - onset) / NS_PER_MS, abs=1e-9)
        assert resp["value"] == resp["rt_ms"]
        assert resp["is_lapse"] == int(target >= 500.0)


def test_isi_bounds_and_full_seconds():
    engine, _ = make_engine()
    draws = [engine.draw_isi_s() for _ in range(5000)]
    assert min(draws) >= 2.0 and max(draws) <= 10.0
    assert set(draws) == {2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0}
    cont, _ = make_engine(isi_step_s=0)
    cdraws = [cont.draw_isi_s() for _ in range(2000)]
    assert 2.0 <= min(cdraws) and max(cdraws) <= 10.0
    assert len(set(cdraws)) > 1000  # continuous


def test_isi_measured_from_last_response():
    engine, clock = make_engine()
    engine.start()
    wait_for_stimulus(engine, clock)
    clock.advance_ms(300)
    (resp,) = engine.press()
    isi_ms = engine.current_isi_ms
    assert engine.next_onset_mono_ns - resp["t_mono_ns"] == round(isi_ms * NS_PER_MS)
    stim = wait_for_stimulus(engine, clock, step_ms=1.0)
    (s,) = [e for e in stim if e["event_type"] == "pvt_stimulus"]
    assert s["value"] == isi_ms
    assert (s["t_mono_ns"] - resp["t_mono_ns"]) / NS_PER_MS == pytest.approx(isi_ms, abs=1.0)


def test_false_start_during_isi_restarts_isi():
    engine, clock = make_engine()
    engine.start()
    clock.advance_ms(1500)  # inside the first ISI (>= 2 s)
    (fs,) = engine.press()
    assert fs["event_type"] == "pvt_false_start"
    assert fs["is_false_start"] == 1 and fs["rt_ms"] is None
    assert json.loads(fs["meta_json"])["kind"] == "no_stimulus"
    assert engine.next_onset_mono_ns - fs["t_mono_ns"] == round(engine.current_isi_ms * NS_PER_MS)
    assert engine.feedback_text(clock.t_mono_ns) == "FS"


def test_anticipation_below_100ms_is_false_start_not_response():
    engine, clock = make_engine()
    engine.start()
    wait_for_stimulus(engine, clock)
    clock.advance_ms(99.9)
    out = engine.press()
    assert [e["event_type"] for e in out] == ["pvt_false_start"]
    assert out[0]["rt_ms"] == pytest.approx(99.9, abs=1e-6)
    assert out[0]["is_lapse"] == 0
    # exactly 100 ms is a valid response
    wait_for_stimulus(engine, clock)
    clock.advance_ms(100.0)
    assert engine.press()[0]["event_type"] == "pvt_response"


def test_omission_after_timeout_counts_as_lapse():
    engine, clock = make_engine(timeout_ms=5000)
    engine.start()
    wait_for_stimulus(engine, clock)
    clock.advance_ms(4999)
    assert engine.tick() == []
    clock.advance_ms(1)
    (om,) = engine.tick()
    assert om["event_type"] == "pvt_omission"
    assert om["is_omission"] == 1 and om["is_lapse"] == 1 and om["rt_ms"] is None
    assert engine.state == "isi"


def test_block_ends_with_last_response_after_duration():
    engine, clock = make_engine(duration_s=20)
    engine.start()
    while not engine.done:
        out = wait_for_stimulus(engine, clock)
        if engine.done:
            break
        clock.advance_ms(300)
        engine.press()
    last = engine.events[-1]
    assert last["event_type"] == "pvt_block_end"
    elapsed = (last["t_mono_ns"] - engine.block_start_mono_ns) / NS_PER_S
    assert 20.0 <= elapsed <= 20.0 + 10.0 + 0.301
    # no stimulus is started after the duration has elapsed
    stims = [e for e in engine.events if e["event_type"] == "pvt_stimulus"]
    assert all((s["t_mono_ns"] - engine.block_start_mono_ns) / NS_PER_S < 20.0 for s in stims)


def test_engine_rejects_invalid_config():
    with pytest.raises(ValueError):
        PVTConfig(isi_min_s=5, isi_max_s=2).validate()
    with pytest.raises(ValueError):
        PVTConfig(feedback_s=2.0, isi_min_s=2.0).validate()
    with pytest.raises(ValueError):
        PVTConfig(lapse_ms=50, false_start_ms=100).validate()


def test_full_session_simulated_writes_valid_csv(tmp_path):
    clock = FakeClock()
    rng = random.Random(7)
    rts = {}

    def responder(i):
        if i == 3:
            return None          # omission
        if i == 5:
            return 50.0          # anticipation -> false start
        rt = max(150.0, rng.gauss(320, 80))
        rts[i] = rt
        return rt

    ui = SimulatedUI(clock, responder)
    path = tmp_path / "P99_S100_20261130_events.csv"
    writer = EventWriter(path)
    cfg = PVTConfig(seed=11, timeout_ms=3000)
    plan = build_plan(pvt_s=120, rest_open_s=5, rest_closed_s=5)
    summary = run_session(plan, cfg, ui, writer, clock, session_id="P99_S100_20261130",
                          poll_s=0.002)
    writer.close()

    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert list(rows[0].keys()) == CSV_COLUMNS
    types = [r["event_type"] for r in rows]
    assert types[0] == "session_start" and types[-1] == "session_end"
    for k in ("rest_eyes_open_start", "rest_eyes_open_end", "rest_eyes_closed_start",
              "rest_eyes_closed_end", "pvt_block_start", "pvt_block_end"):
        assert types.count(k) == 1
    mono = [int(r["t_mono_ns"]) for r in rows]
    assert mono == sorted(mono)
    assert all(int(r["t_unix_ns"]) // NS_PER_MS == int(r["t_unix_ms"]) for r in rows)

    c = Counter(types)
    assert c["pvt_omission"] == 1 and c["pvt_false_start"] == 1
    n_stim = c["pvt_stimulus"]
    # ISI mean 6 s + RT: 120 s / ~6.3 s ~ 19 stimuli; allow slack for the omission.
    assert 12 <= n_stim <= 26
    assert n_stim == c["pvt_response"] + c["pvt_omission"] + c["pvt_false_start"]
    assert summary["n_stimuli"] == n_stim

    # every response RT equals the simulated RT (< 1 ms) and equals t_resp - t_stim
    stim_t = {r["trial"]: int(r["t_mono_ns"]) for r in rows if r["event_type"] == "pvt_stimulus"}
    for r in rows:
        if r["event_type"] == "pvt_response":
            i = int(r["trial"])
            assert abs(float(r["rt_ms"]) - rts[i]) < 1.0
            assert float(r["rt_ms"]) == pytest.approx(
                (int(r["t_mono_ns"]) - stim_t[r["trial"]]) / NS_PER_MS, abs=1e-6)


def test_summarize_counts():
    events = [
        {"event_type": "pvt_stimulus", "rt_ms": None, "is_lapse": None},
        {"event_type": "pvt_response", "rt_ms": 250.0, "is_lapse": 0},
        {"event_type": "pvt_stimulus", "rt_ms": None, "is_lapse": None},
        {"event_type": "pvt_response", "rt_ms": 500.0, "is_lapse": 1},
        {"event_type": "pvt_stimulus", "rt_ms": None, "is_lapse": None},
        {"event_type": "pvt_omission", "rt_ms": None, "is_lapse": 1},
    ]
    s = summarize(events)
    assert s["n_stimuli"] == 3 and s["n_lapses"] == 2 and s["n_omissions"] == 1
    assert s["median_rt_ms"] == 375.0
    assert s["mean_speed_1_per_s"] == pytest.approx((4.0 + 2.0) / 2)


def test_cli_simulate_writes_events_and_meta(tmp_path, capsys):
    rc = main(["--simulate", "--duration-s", "30", "--seed", "3", "--participant", "P99",
               "--session-id", "P99_S100_20261130", "--out-dir", str(tmp_path)])
    assert rc == 0
    events = tmp_path / "P99_S100_20261130_events.csv"
    meta = json.loads((tmp_path / "P99_S100_20261130_pvt_meta.json").read_text())
    assert events.exists()
    assert meta["schema"] == "brainpause.pvt_meta.v1"
    assert meta["clock"]["clocks"]["monotonic"]["monotonic"] is True
    assert meta["summary"]["n_stimuli"] >= 2


class MarkerUI(SimulatedUI):
    """Simulated UI that also presses M at given fake-clock offsets (s)."""

    def __init__(self, clock, responder, marker_offsets_s):
        super().__init__(clock, responder)
        self.t0 = clock.t_mono_ns
        self.marks = [self.t0 + round(s * NS_PER_S) for s in marker_offsets_s]

    def poll_key(self, timeout_s):
        step = round(timeout_s * NS_PER_S)
        if self.marks and self.marks[0] <= self.clock.t_mono_ns + step:
            self.clock.set_mono_ns(max(self.marks.pop(0), self.clock.t_mono_ns))
            return "m", self.clock.now()
        return super().poll_key(timeout_s)


def test_sync_phases_and_markers(tmp_path):
    clock = FakeClock()
    ui = MarkerUI(clock, lambda i: 300.0, marker_offsets_s=[1.0, 6.0, 11.0])
    writer = EventWriter(tmp_path / "e.csv")
    plan = build_plan(pvt_s=20, rest_open_s=3, rest_closed_s=3, sync_s=15)
    assert [p.kind for p in plan] == ["sync_begin", "rest_eyes_open", "rest_eyes_closed",
                                      "pvt", "sync_end"]
    run_session(plan, PVTConfig(seed=1), ui, writer, clock, session_id="S", poll_s=0.005)
    writer.close()
    with open(tmp_path / "e.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    markers = [r for r in rows if r["event_type"] == "marker"]
    key_marks = [r for r in markers if r["value"] == "1.0"]
    assert len(key_marks) == 3
    assert [json.loads(r["meta_json"])["phase"] for r in key_marks] == ["sync_begin"] * 3
    assert (int(key_marks[0]["t_mono_ns"]) - ui.t0) == 1 * NS_PER_S
    bounds = [json.loads(r["meta_json"]) for r in markers if r["value"] == ""]
    assert [(b["phase"], b["boundary"]) for b in bounds] == [
        ("sync_begin", "begin"), ("sync_begin", "end"), ("sync_end", "begin"), ("sync_end", "end")]
