"""Edge Gateway Layer — Stateful Alert Budget & Refractory Decision Engine.

WHY THIS MODULE EXISTS
----------------------
Alarm fatigue is one of the most dangerous usability failures in clinical
monitoring systems.  Studies show that when healthcare professionals are
bombarded with frequent, often false-positive alerts, they begin to ignore
ALL alerts — including genuine critical ones.

This module exists to enforce **three independent suppression mechanisms**
that together prevent alarm fatigue while still detecting sustained vigilance
drops:

    1. **Temporal Persistence** (default: 30 seconds of *signal time*)
       A vigilance drop must be sustained for N seconds before qualifying as
       genuine.  Persistence is measured in seconds, NOT in number of windows:
       either from the window timestamps (span of the streak plus one window
       step) or, when a window step is declared, as ``windows x step``.  The
       rule therefore behaves the same at 1 Hz (1 s windows) and at 0.125 Hz
       (8 s windows), and does not depend on the replay/playback cadence.
       Timestamp gaps larger than ``max_gap_seconds`` reset the streak.

    2. **Refractory Cooling Period** (default: 20 minutes)
       After an alert fires, the engine enters a "cooling off" state.  No
       new alert can fire during this period, giving the user time to act
       on the previous alert without being interrupted again.

    3. **Hourly Rolling Budget** (default: ≤ 2 alerts/hour)
       Even if persistence and refractory conditions are both met, the engine
       enforces a hard cap on the total number of alerts within any 60-minute
       sliding window.  This provides an absolute worst-case guarantee on
       alert frequency.

HOW IT WORKS
------------
``AlertDecisionEngine`` is a **stateful** object — it maintains:
    - ``consecutive_drop_seconds``: sustained drop duration in seconds
      (reset on low probability, unusable signal, or a timestamp gap).
    - ``consecutive_drop_windows``: number of windows in the current streak.
    - ``last_alert_timestamp``: used to check the refractory window.
    - ``alert_history``: list of alert timestamps for the rolling budget.

Each call to ``process_window()`` updates state and returns an
``AlertDecisionResult`` describing the decision and its reasoning.

CRITICAL INTERACTION WITH QUALITY GATE
--------------------------------------
Windows marked as ``indeterminate`` by the Quality Gate reset the
persistence counter to zero, as do timestamp gaps (missing windows).  This is intentional:
if the signal is unreliable, the system cannot be confident that the drop
is genuine, and starting the count over is the conservative (safe) choice.
"""

import math
from collections import deque
from datetime import datetime, timezone, timedelta
from typing import Deque, List, Optional
from pydantic import BaseModel, Field
from src.config_loader import DecisionConfig

# Upper bound for an inter-window interval inferred from timestamps when no
# step is declared.  A larger delta is always treated as a gap (missing data),
# never as the window cadence.  15 s covers the 8 s windows used in tests.
_MAX_INFERRED_STEP_S = 15.0
# Default gap tolerance, as a multiple of the window step.
_DEFAULT_GAP_FACTOR = 3.0
# Number of recent non-gap deltas used for the median cadence estimate.
_STEP_HISTORY = 20


class AlertDecisionResult(BaseModel):
    """Structured result returned by the decision engine after evaluating
    a single EEG window against persistence, refractory, and budget rules.

    This model is consumed by:
    - ``gateway_main.py`` → for logging and telemetry output.
    - ``fhir_builder.py`` → to encode the ``alert-triggered`` boolean
      component inside the FHIR R4 Observation resource.
    - ``app_streamlit.py`` → to render alert banners on the dashboard.
    """
    trigger_alert: bool = Field(
        description="True if all three conditions are met and an alert should be dispatched",
    )
    reason: str = Field(
        description="Human-readable explanation of why the alert was or was not triggered",
    )
    sustained_seconds: int = Field(
        description="Sustained drop duration in seconds of signal time (floor)",
    )
    alerts_in_last_hour: int = Field(
        description="Number of alerts already triggered in the rolling 60-minute window",
    )
    in_refractory: bool = Field(
        description="True if the engine is currently within the refractory cooling period",
    )
    budget_exceeded: bool = Field(
        description="True if the hourly alert budget has been fully consumed",
    )
    sustained_windows: int = Field(
        default=0,
        description="Number of consecutive above-threshold windows in the current streak",
    )
    window_step_seconds: Optional[float] = Field(
        default=None,
        description="Window step used for this decision (declared or inferred from timestamps)",
    )
    gap_detected: bool = Field(
        default=False,
        description="True if a timestamp gap larger than max_gap_seconds preceded this window",
    )


class AlertDecisionEngine:
    """Stateful decision engine that enforces persistence, refractory, and
    hourly budget rules to prevent alarm fatigue.

    Persistence is time-based.  Two ways to obtain the duration:

    * **Declared step** (``window_step_seconds`` set): every above-threshold
      window contributes exactly ``window_step_seconds`` of signal time.  Use
      this when replaying recorded windows faster or slower than real time
      (e.g. 8 s windows replayed at 1 window/s): 30 s are reached after 4
      windows regardless of playback speed.
    * **Inferred from timestamps** (default): sustained duration = timestamp
      of the current window − timestamp of the first window of the streak +
      one window step, where the step is the median of recent inter-window
      intervals.  This is real elapsed time for live acquisition.

    In both modes, an interval between consecutive windows larger than
    ``max_gap_seconds`` (default ``3 x step``) is a gap: the streak restarts.
    A single instance must be reused for the entire session.
    """

    def __init__(
        self,
        config: Optional[DecisionConfig] = None,
        window_step_seconds: Optional[float] = None,
        max_gap_seconds: Optional[float] = None,
    ):
        """Initialises the decision engine with policy configuration.

        Args:
            config: ``DecisionConfig`` instance defining persistence duration,
                    probability threshold, refractory period, and hourly budget.
                    Falls back to safe defaults if ``None``.
            window_step_seconds: Declared interval between window starts, in
                    seconds of signal time.  Overrides
                    ``config.window_step_seconds`` when that field exists.
                    ``None`` = infer from timestamps.
            max_gap_seconds: Interval above which consecutive windows are
                    treated as a gap.  ``None`` = ``3 x step``.
        """
        self.config = config or DecisionConfig()

        if window_step_seconds is None:
            window_step_seconds = getattr(self.config, "window_step_seconds", None)
        if max_gap_seconds is None:
            max_gap_seconds = getattr(self.config, "max_gap_seconds", None)
        if window_step_seconds is not None and window_step_seconds <= 0:
            raise ValueError("window_step_seconds must be > 0")
        if max_gap_seconds is not None and max_gap_seconds <= 0:
            raise ValueError("max_gap_seconds must be > 0")
        self.window_step_seconds: Optional[float] = window_step_seconds
        self.max_gap_seconds: Optional[float] = max_gap_seconds

        # Persistence state.
        self.consecutive_drop_seconds: int = 0
        self.consecutive_drop_windows: int = 0
        self._sustained_s: float = 0.0
        self._streak_start: Optional[datetime] = None
        self._last_timestamp: Optional[datetime] = None
        self._recent_deltas: Deque[float] = deque(maxlen=_STEP_HISTORY)

        # Timestamp of the most recently dispatched alert — used to enforce
        # the refractory cooling period.
        self.last_alert_timestamp: Optional[datetime] = None

        # Rolling history of all alert timestamps within the current hour —
        # used to enforce the hourly budget cap.
        self.alert_history: List[datetime] = []

    # ------------------------------------------------------------------
    # Cadence helpers
    # ------------------------------------------------------------------
    def current_step_seconds(self) -> float:
        """Window step in seconds: declared, else median of recent intervals, else 1.0."""
        if self.window_step_seconds is not None:
            return float(self.window_step_seconds)
        if self._recent_deltas:
            ordered = sorted(self._recent_deltas)
            mid = len(ordered) // 2
            if len(ordered) % 2:
                return ordered[mid]
            return 0.5 * (ordered[mid - 1] + ordered[mid])
        return 1.0

    def _gap_threshold(self) -> float:
        if self.max_gap_seconds is not None:
            return float(self.max_gap_seconds)
        return _DEFAULT_GAP_FACTOR * self.current_step_seconds()

    def _observe_interval(self, now: datetime) -> bool:
        """Updates the cadence estimate; returns True if a gap precedes ``now``."""
        if self._last_timestamp is None:
            return False
        delta = (now - self._last_timestamp).total_seconds()
        if delta <= 0:
            # Duplicate or out-of-order timestamp: not a gap, no cadence info.
            return False
        if self.window_step_seconds is None and not self._recent_deltas and self.max_gap_seconds is None:
            # Bootstrap: the first interval defines the cadence unless it is
            # implausibly long for a window step.
            if delta > _MAX_INFERRED_STEP_S:
                return True
            self._recent_deltas.append(delta)
            return False
        if delta > self._gap_threshold() or (
            self.window_step_seconds is None and delta > _MAX_INFERRED_STEP_S
        ):
            return True
        if self.window_step_seconds is None:
            self._recent_deltas.append(delta)
        return False

    def _reset_streak(self) -> None:
        self._streak_start = None
        self._sustained_s = 0.0
        self.consecutive_drop_windows = 0
        self.consecutive_drop_seconds = 0

    def _clean_alert_history(self, current_time: datetime) -> None:
        """Removes alert timestamps older than 60 minutes from history.

        This implements the "sliding window" aspect of the hourly budget.
        Old alerts that have scrolled out of the 60-minute window no longer
        count toward the budget, allowing new alerts to fire.

        Args:
            current_time: Reference timestamp for the current window.
        """
        one_hour_ago = current_time - timedelta(hours=1)
        self.alert_history = [ts for ts in self.alert_history if ts > one_hour_ago]

    def process_window(
        self,
        p_vigilance_drop: Optional[float],
        is_usable: bool,
        timestamp: Optional[datetime] = None,
    ) -> AlertDecisionResult:
        """Evaluates a single window against all three suppression mechanisms.

        The evaluation follows a strict priority order:
            1. Persistence check   → must be met first.
            2. Refractory check    → suppresses if within cooling period.
            3. Budget check        → suppresses if hourly cap reached.
            4. Fire alert          → only if ALL conditions pass.

        Args:
            p_vigilance_drop: Estimated probability of vigilance drop,
                              in the range [0.0, 1.0] (``None`` when unknown).
            is_usable: Boolean from ``QualityGate`` — ``True`` if the window's
                       signal quality is trustworthy.
            timestamp: Datetime of the window (signal time).  If ``None``, a
                       synthetic clock advances by one window step per call
                       (starting at UTC now), so callers without timestamps
                       still get time-consistent persistence.

        Returns:
            ``AlertDecisionResult`` containing the trigger decision, a
            human-readable reason, and current engine state metrics.
        """
        if timestamp is None:
            if self._last_timestamp is None:
                now = datetime.now(timezone.utc)
            else:
                now = self._last_timestamp + timedelta(seconds=self.current_step_seconds())
        else:
            now = timestamp

        # --- Step 1: Clean expired entries from the rolling alert history ---
        self._clean_alert_history(now)
        alerts_in_last_hour = len(self.alert_history)

        # --- Step 2: Update time-based persistence ---
        gap_detected = self._observe_interval(now)
        if gap_detected:
            self._reset_streak()
        step = self.current_step_seconds()

        above = (
            is_usable
            and p_vigilance_drop is not None
            and not (isinstance(p_vigilance_drop, float) and math.isnan(p_vigilance_drop))
            and p_vigilance_drop >= self.config.probability_threshold
        )
        if above:
            if self._streak_start is None:
                self._streak_start = now
            self.consecutive_drop_windows += 1
            if self.window_step_seconds is not None:
                # Declared step: signal time = windows x step (cadence-independent).
                self._sustained_s = self.consecutive_drop_windows * step
            else:
                # Inferred: elapsed timestamp span plus the current window.
                span = (now - self._streak_start).total_seconds()
                self._sustained_s = max(span, 0.0) + step
            self.consecutive_drop_seconds = int(math.floor(self._sustained_s + 1e-6))
        else:
            self._reset_streak()
        self._last_timestamp = now

        persistence_met = self._sustained_s + 1e-6 >= self.config.persistence_n_seconds

        # --- Step 3: Check refractory cooling period ---
        in_refractory = False
        if self.last_alert_timestamp is not None:
            refractory_delta = timedelta(minutes=self.config.refractory_minutes)
            if now < (self.last_alert_timestamp + refractory_delta):
                in_refractory = True

        # --- Step 4: Check hourly rolling budget ---
        budget_exceeded = (alerts_in_last_hour >= self.config.max_alerts_per_hour)

        # --- Step 5: Make the final decision ---
        if not persistence_met:
            reason = (
                f"Persistence not met ({self.consecutive_drop_seconds}/"
                f"{self.config.persistence_n_seconds}s, "
                f"{self.consecutive_drop_windows} window(s) of {step:g}s)"
            )
            if gap_detected:
                reason += "; streak restarted after a timestamp gap"
            trigger_alert = False

        elif in_refractory:
            time_left = (
                self.last_alert_timestamp
                + timedelta(minutes=self.config.refractory_minutes)
                - now
            )
            mins_left = max(0, int(time_left.total_seconds() // 60))
            reason = f"Alert suppressed: In refractory period (~{mins_left}m remaining)"
            trigger_alert = False

        elif budget_exceeded:
            reason = (
                f"Alert suppressed: Hourly alert budget exceeded "
                f"({alerts_in_last_hour}/{self.config.max_alerts_per_hour} "
                f"alerts in past hour)"
            )
            trigger_alert = False

        else:
            trigger_alert = True
            reason = (
                f"Sustained vigilance drop detected "
                f"({self.consecutive_drop_seconds}s >= "
                f"{self.config.persistence_n_seconds}s). Dispatching alert."
            )
            self.last_alert_timestamp = now
            self.alert_history.append(now)

        return AlertDecisionResult(
            trigger_alert=trigger_alert,
            reason=reason,
            sustained_seconds=self.consecutive_drop_seconds,
            alerts_in_last_hour=len(self.alert_history),
            in_refractory=in_refractory,
            budget_exceeded=budget_exceeded,
            sustained_windows=self.consecutive_drop_windows,
            window_step_seconds=step,
            gap_detected=gap_detected,
        )
