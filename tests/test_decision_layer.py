"""Unit tests for the AlertDecisionEngine (persistence, refractory, hourly budget).

These tests verify the three independent alarm-fatigue prevention mechanisms:

    1. **Persistence requirement**: An alert only fires after N consecutive
       seconds of sustained vigilance drop above the threshold.
    2. **Persistence reset**: Low probability or indeterminate (rejected)
       windows reset the persistence counter to zero.
    3. **Refractory period**: Alerts are suppressed during the cooling-off
       window after a dispatched alert.
    4. **Hourly budget**: No more than ``max_alerts_per_hour`` alerts are
       allowed within any rolling 60-minute window.

Each test uses shortened thresholds (e.g. persistence_n_seconds=5 instead
of 30) to keep execution fast while still exercising the same logic paths.
"""

from datetime import datetime, timezone, timedelta
import pytest
from src.config_loader import DecisionConfig
from src.decision_layer import AlertDecisionEngine


def test_persistence_requirement():
    """Verifies that exactly 30 consecutive above-threshold windows are
    required before the first alert fires.

    This test processes 29 windows and asserts that none of them trigger
    an alert, then processes the 30th window and asserts that it DOES
    trigger.  The sustained_seconds counter is verified at each step.

    WHY: Without temporal persistence, every single window above 0.70
    would trigger an alert — leading to dozens of false alarms per minute.
    """
    config = DecisionConfig(
        persistence_n_seconds=30,
        probability_threshold=0.70,
        refractory_minutes=20,
        max_alerts_per_hour=2,
    )
    engine = AlertDecisionEngine(config)
    start_time = datetime(2026, 1, 1, 10, 0, 0, tzinfo=timezone.utc)

    # Process 29 windows exceeding threshold — none should trigger.
    for i in range(29):
        ts = start_time + timedelta(seconds=i)
        res = engine.process_window(p_vigilance_drop=0.80, is_usable=True, timestamp=ts)
        assert res.trigger_alert is False
        assert res.sustained_seconds == i + 1

    # 30th window should trigger the first alert.
    ts_30 = start_time + timedelta(seconds=29)
    res_30 = engine.process_window(p_vigilance_drop=0.80, is_usable=True, timestamp=ts_30)
    assert res_30.trigger_alert is True
    assert res_30.sustained_seconds == 30
    assert res_30.alerts_in_last_hour == 1


def test_persistence_reset_on_low_prob_or_indeterminate():
    """Verifies that the persistence counter resets to zero when an
    indeterminate window interrupts a streak of above-threshold windows.

    WHY: If the signal is unreliable (quality gate failed), the system
    cannot be confident that the vigilance drop is genuine.  Resetting the
    counter is the conservative (safe) choice — it prevents false alerts
    caused by coincidental noise.
    """
    config = DecisionConfig(persistence_n_seconds=30, probability_threshold=0.70)
    engine = AlertDecisionEngine(config)
    start_time = datetime(2026, 1, 1, 10, 0, 0, tzinfo=timezone.utc)

    # Build up 10 consecutive above-threshold windows.
    for i in range(10):
        engine.process_window(p_vigilance_drop=0.80, is_usable=True, timestamp=start_time + timedelta(seconds=i))
    assert engine.consecutive_drop_seconds == 10

    # 11th window is indeterminate → must reset the counter.
    res_indet = engine.process_window(
        p_vigilance_drop=0.85,
        is_usable=False,
        timestamp=start_time + timedelta(seconds=10),
    )
    assert res_indet.sustained_seconds == 0
    assert res_indet.trigger_alert is False


def test_refractory_period_suppression():
    """Verifies that alerts are suppressed during the 20-minute refractory
    cooling period after a dispatched alert.

    The test triggers a first alert, then attempts a second alert 5 minutes
    later (well within the 20-minute refractory window).  The second
    attempt must be suppressed with ``in_refractory=True``.

    WHY: Without a refractory period, the engine could fire back-to-back
    alerts every 30 seconds (the persistence duration), overwhelming the
    user with repetitive notifications.
    """
    config = DecisionConfig(
        persistence_n_seconds=5,  # Shortened for fast test execution
        probability_threshold=0.70,
        refractory_minutes=20,
        max_alerts_per_hour=5,
    )
    engine = AlertDecisionEngine(config)
    t0 = datetime(2026, 1, 1, 10, 0, 0, tzinfo=timezone.utc)

    # Trigger the first alert after 5 consecutive drop windows.
    for i in range(5):
        res = engine.process_window(0.80, True, t0 + timedelta(seconds=i))
    assert res.trigger_alert is True

    # Attempt a second alert 5 minutes later (within the 20-min refractory).
    t_5m = t0 + timedelta(minutes=5)
    for i in range(5):
        res2 = engine.process_window(0.85, True, t_5m + timedelta(seconds=i))

    assert res2.trigger_alert is False
    assert res2.in_refractory is True
    assert "refractory" in res2.reason.lower()


def test_hourly_alert_budget_limit():
    """Verifies that the maximum of 2 alerts per rolling hour is enforced.

    The test triggers two alerts (at t=0 and t=15min), then attempts a
    third at t=30min.  The third attempt must be suppressed even though
    persistence and refractory conditions are both satisfied, because the
    hourly budget of 2 has been consumed.

    WHY: The hourly budget is the ultimate safety net — even if persistence
    and refractory thresholds are misconfigured (too short), the budget
    cap guarantees that the user receives at most 2 alerts per hour.
    """
    config = DecisionConfig(
        persistence_n_seconds=5,
        probability_threshold=0.70,
        refractory_minutes=10,
        max_alerts_per_hour=2,
    )
    engine = AlertDecisionEngine(config)
    t0 = datetime(2026, 1, 1, 10, 0, 0, tzinfo=timezone.utc)

    # --- Alert #1 at t=0 ---
    res_list_1 = [engine.process_window(0.80, True, t0 + timedelta(seconds=i)) for i in range(5)]
    assert any(r.trigger_alert for r in res_list_1)

    # Reset persistence counter with a normal window.
    engine.process_window(0.20, True, t0 + timedelta(seconds=10))

    # --- Alert #2 at t=15min (after 10-min refractory expires) ---
    t_15m = t0 + timedelta(minutes=15)
    res_list_2 = [engine.process_window(0.80, True, t_15m + timedelta(seconds=i)) for i in range(5)]
    assert any(r.trigger_alert for r in res_list_2)

    # Reset persistence counter again.
    engine.process_window(0.20, True, t_15m + timedelta(seconds=10))

    # --- Alert #3 attempt at t=30min (refractory passed, but budget=2 reached) ---
    t_30m = t0 + timedelta(minutes=30)
    res_list_3 = [engine.process_window(0.80, True, t_30m + timedelta(seconds=i)) for i in range(5)]
    assert not any(r.trigger_alert for r in res_list_3)
    last_res = res_list_3[-1]
    assert last_res.budget_exceeded is True
    assert "budget exceeded" in last_res.reason.lower()


# ---------------------------------------------------------------------------
# Time-based persistence (independent of window cadence)
# ---------------------------------------------------------------------------

def _drop_cfg(**kw):
    base = dict(persistence_n_seconds=30, probability_threshold=0.70,
                refractory_minutes=20, max_alerts_per_hour=2)
    base.update(kw)
    return DecisionConfig(**base)


T0 = datetime(2026, 11, 30, 21, 0, 0, tzinfo=timezone.utc)


def _first_fire(engine, step_s, n, p=0.9, playback_step_s=None):
    """Feeds n above-threshold windows; returns 1-based index of first alert."""
    ts_step = playback_step_s if playback_step_s is not None else step_s
    for i in range(n):
        res = engine.process_window(p, True, T0 + timedelta(seconds=i * ts_step))
        if res.trigger_alert:
            return i + 1, res
    return None, res


def test_persistence_1hz_inferred_fires_after_30s():
    idx, res = _first_fire(AlertDecisionEngine(_drop_cfg()), 1.0, 60)
    assert idx == 30
    assert res.sustained_seconds == 30
    assert res.window_step_seconds == pytest.approx(1.0)


def test_persistence_0125hz_inferred_fires_after_4_windows():
    """8 s windows: 4 windows cover 32 s >= 30 s (window-count rule needed 30 windows = 240 s)."""
    engine = AlertDecisionEngine(_drop_cfg())
    idx, res = _first_fire(engine, 8.0, 10)
    assert idx == 4
    assert res.sustained_seconds == 32
    assert res.sustained_windows == 4
    assert res.window_step_seconds == pytest.approx(8.0)


def test_persistence_declared_step_ignores_playback_cadence():
    """8 s windows replayed at 1 window/s: declared step keeps signal time."""
    engine = AlertDecisionEngine(_drop_cfg(), window_step_seconds=8.0)
    idx, res = _first_fire(engine, 8.0, 10, playback_step_s=1.0)
    assert idx == 4
    assert res.sustained_seconds == 32


def test_persistence_declared_step_1hz():
    engine = AlertDecisionEngine(_drop_cfg(), window_step_seconds=1.0)
    idx, _ = _first_fire(engine, 1.0, 60)
    assert idx == 30


def test_gap_resets_streak_1hz():
    engine = AlertDecisionEngine(_drop_cfg())
    for i in range(20):
        engine.process_window(0.9, True, T0 + timedelta(seconds=i))
    assert engine.consecutive_drop_seconds == 20
    # 10 s without windows (> 3 x 1 s): streak restarts at the next window.
    res = engine.process_window(0.9, True, T0 + timedelta(seconds=29))
    assert res.gap_detected is True
    assert res.sustained_seconds == 1
    assert res.trigger_alert is False


def test_gap_resets_streak_0125hz():
    engine = AlertDecisionEngine(_drop_cfg())
    for i in range(3):
        engine.process_window(0.9, True, T0 + timedelta(seconds=8 * i))
    assert engine.consecutive_drop_seconds == 24
    # Next window arrives 40 s later (> 3 x 8 s): gap, no alert.
    res = engine.process_window(0.9, True, T0 + timedelta(seconds=16 + 40))
    assert res.gap_detected is True
    assert res.trigger_alert is False
    assert res.sustained_seconds == 8


def test_small_jitter_and_single_missing_window_are_not_gaps():
    engine = AlertDecisionEngine(_drop_cfg())
    times = [0, 1.1, 1.9, 3.0, 5.0]  # one missing window between 3.0 and 5.0
    for t in times:
        res = engine.process_window(0.9, True, T0 + timedelta(seconds=t))
        assert res.gap_detected is False
    assert res.sustained_seconds == 6  # 5 s span + 1 s step


def test_unusable_window_still_resets_streak_with_timestamps():
    engine = AlertDecisionEngine(_drop_cfg())
    for i in range(3):
        engine.process_window(0.9, True, T0 + timedelta(seconds=8 * i))
    res = engine.process_window(0.9, False, T0 + timedelta(seconds=24))
    assert res.sustained_seconds == 0
    res = engine.process_window(None, False, T0 + timedelta(seconds=32))
    assert res.sustained_seconds == 0 and res.trigger_alert is False


def test_refractory_and_hourly_cap_hold_with_8s_windows():
    engine = AlertDecisionEngine(_drop_cfg(refractory_minutes=20, max_alerts_per_hour=2))
    fired = []
    # 70 minutes of continuous drop at 0.125 Hz.
    for i in range(int(70 * 60 / 8)):
        ts = T0 + timedelta(seconds=8 * i)
        if engine.process_window(0.9, True, ts).trigger_alert:
            fired.append((ts - T0).total_seconds())
    # First at 24 s (4th window), then each time refractory (1200 s) expires.
    assert fired[0] == 24
    assert all(b - a >= 1200 for a, b in zip(fired, fired[1:]))
    # Never more than 2 alerts in any rolling hour.
    for t in fired:
        assert sum(1 for u in fired if t - 3600 < u <= t) <= 2


def test_no_timestamp_uses_synthetic_clock():
    engine = AlertDecisionEngine(_drop_cfg(), window_step_seconds=8.0)
    results = [engine.process_window(0.9, True) for _ in range(4)]
    assert [r.trigger_alert for r in results] == [False, False, False, True]


def test_invalid_declared_step_rejected():
    with pytest.raises(ValueError):
        AlertDecisionEngine(_drop_cfg(), window_step_seconds=0)
