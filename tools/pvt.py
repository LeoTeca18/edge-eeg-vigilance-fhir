#!/usr/bin/env python3
"""Minimal Psychomotor Vigilance Test (PVT) for BrainPause sessions.

Standard-library only. Uses a tkinter full-screen window when tkinter is
available, otherwise a raw-mode terminal (POSIX termios or Windows msvcrt).

Task parameters follow the standard 10-min PVT described by Basner & Dinges,
SLEEP 2011;34(5):581-591, doi:10.1093/sleep/34.5.581, Table 3 (p. 586):
  * visual millisecond counter as stimulus;
  * inter-stimulus interval (ISI) 2-10 s, measured from the last response to
    the next stimulus, drawn in full seconds;
  * response time (RT) shown for 1 s;
  * false start = response without a stimulus or RT < 100 ms (shown as "FS");
  * lapse = RT >= 500 ms;
  * counter times out after 30,000 ms; the stimulus counts as a lapse;
  * the test stops with the last response after 10 min have elapsed.

Every event is timestamped with ``time.monotonic_ns()`` (same clock as the
EEG capture on the same host) and ``time.time_ns()`` (wall clock, UTC epoch).
The timing logic (``PVTEngine``) is decoupled from the UI so that it can be
unit-tested with a fake clock.

Not measured: keyboard and display latency. INFERENCE (confidence medium):
tens of milliseconds, roughly constant within a session, so it shifts all RTs
of one session by a similar amount and matters little for within-person
comparisons; it does matter for comparisons across machines.

Usage examples::

    python tools/pvt.py --participant P01 --session-id P01_S100_20261130
    python tools/pvt.py --participant P01 --session-id P01_S100_20261130 \
        --sync-s 20 --rest-open-s 120 --rest-closed-s 120 --duration-s 600
    python tools/pvt.py --simulate --duration-s 120 --out-dir /tmp/pvt_demo

Keys: SPACE = response, M = manual marker, Q/ESC = abort (logged).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import random
import socket
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Optional, Protocol

EVENTS_SCHEMA = "brainpause.events.v1"
META_SCHEMA = "brainpause.pvt_meta.v1"

# C1c core columns first (t_mono_ns, t_unix_ms, event_type, value, meta_json),
# followed by PVT convenience columns.  Consumers of C1c can ignore the extras.
CSV_COLUMNS = [
    "schema",
    "session_id",
    "t_mono_ns",
    "t_unix_ms",
    "event_type",
    "value",
    "meta_json",
    "t_unix_ns",
    "trial",
    "rt_ms",
    "is_lapse",
    "is_false_start",
    "is_omission",
]

NS_PER_MS = 1_000_000
NS_PER_S = 1_000_000_000


# ---------------------------------------------------------------------------
# Clock
# ---------------------------------------------------------------------------
class Clock(Protocol):
    def now(self) -> tuple[int, int]:
        """Return (t_mono_ns, t_unix_ns) read back to back."""


class SystemClock:
    """Host clocks: ``time.monotonic_ns()`` and ``time.time_ns()``."""

    def now(self) -> tuple[int, int]:
        return time.monotonic_ns(), time.time_ns()


class FakeClock:
    """Deterministic clock for tests and simulation."""

    def __init__(self, t_mono_ns: int = 1_000 * NS_PER_S,
                 t_unix_ns: int = 1_764_000_000 * NS_PER_S) -> None:
        self.t_mono_ns = int(t_mono_ns)
        self._unix_offset = int(t_unix_ns) - int(t_mono_ns)

    def now(self) -> tuple[int, int]:
        return self.t_mono_ns, self.t_mono_ns + self._unix_offset

    def advance_ns(self, delta_ns: int) -> None:
        if delta_ns < 0:
            raise ValueError("a monotonic clock cannot go backwards")
        self.t_mono_ns += int(delta_ns)

    def advance_ms(self, delta_ms: float) -> None:
        self.advance_ns(round(delta_ms * NS_PER_MS))

    def set_mono_ns(self, t_mono_ns: int) -> None:
        self.advance_ns(int(t_mono_ns) - self.t_mono_ns)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
@dataclass
class PVTConfig:
    duration_s: float = 600.0
    isi_min_s: float = 2.0
    isi_max_s: float = 10.0
    # Basner & Dinges 2011, Table 3 footnote: full-second ISIs drawn randomly.
    # Set to 0 for a continuous uniform ISI.
    isi_step_s: float = 1.0
    lapse_ms: float = 500.0
    false_start_ms: float = 100.0
    timeout_ms: float = 30_000.0
    feedback_s: float = 1.0
    # Design choice (not specified in Basner & Dinges 2011): after a false
    # start during the ISI, a new ISI is drawn from the time of the press.
    restart_isi_on_false_start: bool = True
    seed: Optional[int] = None

    def validate(self) -> None:
        if self.duration_s <= 0:
            raise ValueError("duration_s must be > 0")
        if not 0 < self.isi_min_s <= self.isi_max_s:
            raise ValueError("need 0 < isi_min_s <= isi_max_s")
        if self.isi_step_s < 0:
            raise ValueError("isi_step_s must be >= 0")
        if self.false_start_ms < 0 or self.lapse_ms <= self.false_start_ms:
            raise ValueError("need 0 <= false_start_ms < lapse_ms")
        if self.timeout_ms <= self.lapse_ms:
            raise ValueError("timeout_ms must be > lapse_ms")
        if self.feedback_s >= self.isi_min_s:
            raise ValueError("feedback_s must be shorter than isi_min_s")

    def isi_values_s(self) -> Optional[list[float]]:
        """Discrete ISI support when ``isi_step_s > 0``; None if continuous."""
        if self.isi_step_s == 0:
            return None
        n = int(round((self.isi_max_s - self.isi_min_s) / self.isi_step_s))
        return [self.isi_min_s + i * self.isi_step_s for i in range(n + 1)]


# ---------------------------------------------------------------------------
# Timing engine (UI-free)
# ---------------------------------------------------------------------------
IDLE, ISI, STIMULUS, DONE = "idle", "isi", "stimulus", "done"


@dataclass
class Feedback:
    text: str
    until_mono_ns: int


class PVTEngine:
    """State machine for one PVT block.

    All methods take ``now = (t_mono_ns, t_unix_ns)``; when omitted, the
    engine reads its clock.  Every method returns the list of events it
    produced (dicts with the CSV columns), so a UI only has to draw and
    forward key presses.
    """

    def __init__(self, config: PVTConfig, clock: Optional[Clock] = None,
                 session_id: str = "", rng: Optional[random.Random] = None) -> None:
        config.validate()
        self.config = config
        self.clock = clock or SystemClock()
        self.session_id = session_id
        self.rng = rng or random.Random(config.seed)
        self.state = IDLE
        self.trial = 0
        self.block_start_mono_ns: Optional[int] = None
        self.next_onset_mono_ns: Optional[int] = None
        self.current_isi_ms: Optional[float] = None
        self.onset_mono_ns: Optional[int] = None
        self.feedback: Optional[Feedback] = None
        self.events: list[dict] = []

    # -- helpers ----------------------------------------------------------
    def _now(self, now: Optional[tuple[int, int]]) -> tuple[int, int]:
        return now if now is not None else self.clock.now()

    def draw_isi_s(self) -> float:
        values = self.config.isi_values_s()
        if values is None:
            return self.rng.uniform(self.config.isi_min_s, self.config.isi_max_s)
        return self.rng.choice(values)

    def _schedule_isi(self, t_mono_ns: int) -> None:
        isi_s = self.draw_isi_s()
        self.current_isi_ms = isi_s * 1000.0
        self.next_onset_mono_ns = t_mono_ns + round(isi_s * NS_PER_S)
        self.state = ISI

    def _elapsed_s(self, t_mono_ns: int) -> float:
        assert self.block_start_mono_ns is not None
        return (t_mono_ns - self.block_start_mono_ns) / NS_PER_S

    def _event(self, now: tuple[int, int], event_type: str, *, value=None,
               rt_ms=None, is_lapse=None, is_false_start=None,
               is_omission=None, meta: Optional[dict] = None,
               trial: Optional[int] = None) -> dict:
        t_mono_ns, t_unix_ns = now
        row = {
            "schema": EVENTS_SCHEMA,
            "session_id": self.session_id,
            "t_mono_ns": int(t_mono_ns),
            "t_unix_ms": int(t_unix_ns // NS_PER_MS),
            "event_type": event_type,
            "value": value,
            "meta_json": json.dumps(meta, sort_keys=True) if meta else None,
            "t_unix_ns": int(t_unix_ns),
            "trial": trial,
            "rt_ms": rt_ms,
            "is_lapse": is_lapse,
            "is_false_start": is_false_start,
            "is_omission": is_omission,
        }
        self.events.append(row)
        return row

    def _finish(self, now: tuple[int, int]) -> list[dict]:
        self.state = DONE
        self.next_onset_mono_ns = None
        return [self._event(now, "pvt_block_end", value=float(self.trial),
                            meta={"n_stimuli": self.trial,
                                  "elapsed_s": round(self._elapsed_s(now[0]), 3)})]

    # -- public API -------------------------------------------------------
    @property
    def done(self) -> bool:
        return self.state == DONE

    @property
    def stimulus_on(self) -> bool:
        return self.state == STIMULUS

    def counter_ms(self, t_mono_ns: int) -> int:
        """Value of the on-screen millisecond counter."""
        if self.onset_mono_ns is None or self.state != STIMULUS:
            return 0
        return int((t_mono_ns - self.onset_mono_ns) // NS_PER_MS)

    def feedback_text(self, t_mono_ns: int) -> Optional[str]:
        if self.feedback and t_mono_ns < self.feedback.until_mono_ns:
            return self.feedback.text
        return None

    def start(self, now: Optional[tuple[int, int]] = None) -> list[dict]:
        if self.state != IDLE:
            raise RuntimeError("engine already started")
        now = self._now(now)
        self.block_start_mono_ns = now[0]
        cfg = self.config
        out = [self._event(now, "pvt_block_start", value=cfg.duration_s,
                           meta={"duration_s": cfg.duration_s,
                                 "isi_min_s": cfg.isi_min_s,
                                 "isi_max_s": cfg.isi_max_s,
                                 "isi_step_s": cfg.isi_step_s,
                                 "lapse_ms": cfg.lapse_ms,
                                 "false_start_ms": cfg.false_start_ms,
                                 "timeout_ms": cfg.timeout_ms,
                                 "seed": cfg.seed})]
        self._schedule_isi(now[0])
        return out

    def tick(self, now: Optional[tuple[int, int]] = None) -> list[dict]:
        """Advance time: start a due stimulus, time out, or end the block."""
        now = self._now(now)
        t = now[0]
        if self.state == ISI:
            if self._elapsed_s(t) >= self.config.duration_s:
                return self._finish(now)
            assert self.next_onset_mono_ns is not None
            if t >= self.next_onset_mono_ns:
                self.trial += 1
                self.state = STIMULUS
                self.onset_mono_ns = t
                self.feedback = None
                return [self._event(now, "pvt_stimulus", value=self.current_isi_ms,
                                    trial=self.trial,
                                    meta={"isi_ms": self.current_isi_ms,
                                          "scheduled_onset_mono_ns": self.next_onset_mono_ns,
                                          "onset_delay_ns": t - self.next_onset_mono_ns})]
            return []
        if self.state == STIMULUS:
            assert self.onset_mono_ns is not None
            waited_ms = (t - self.onset_mono_ns) / NS_PER_MS
            if waited_ms >= self.config.timeout_ms:
                out = [self._event(now, "pvt_omission", value=self.config.timeout_ms,
                                   trial=self.trial, is_lapse=1, is_false_start=0,
                                   is_omission=1,
                                   meta={"note": "timeout; counted as lapse "
                                                 "(Basner & Dinges 2011, Table 3)"})]
                self.feedback = Feedback("TIMEOUT", t + round(self.config.feedback_s * NS_PER_S))
                self.onset_mono_ns = None
                self._after_trial(now, out)
                return out
        return []

    def _after_trial(self, now: tuple[int, int], out: list[dict]) -> None:
        if self._elapsed_s(now[0]) >= self.config.duration_s:
            out.extend(self._finish(now))
        else:
            self._schedule_isi(now[0])

    def press(self, now: Optional[tuple[int, int]] = None) -> list[dict]:
        """Register a response key press."""
        now = self._now(now)
        t = now[0]
        fb_until = t + round(self.config.feedback_s * NS_PER_S)
        if self.state == STIMULUS:
            assert self.onset_mono_ns is not None
            rt_ns = t - self.onset_mono_ns
            rt_ms = rt_ns / NS_PER_MS
            if rt_ms < self.config.false_start_ms:
                out = [self._event(now, "pvt_false_start", value=rt_ms, trial=self.trial,
                                   rt_ms=rt_ms, is_lapse=0, is_false_start=1,
                                   is_omission=0, meta={"kind": "anticipation",
                                                        "rt_ns": rt_ns})]
                self.feedback = Feedback("FS", fb_until)
            else:
                lapse = int(rt_ms >= self.config.lapse_ms)
                out = [self._event(now, "pvt_response", value=rt_ms, trial=self.trial,
                                   rt_ms=rt_ms, is_lapse=lapse, is_false_start=0,
                                   is_omission=0, meta={"rt_ns": rt_ns})]
                self.feedback = Feedback(f"{int(rt_ms)}", fb_until)
            self.onset_mono_ns = None
            self._after_trial(now, out)
            return out
        if self.state == ISI:
            out = [self._event(now, "pvt_false_start", value=None, trial=self.trial,
                               rt_ms=None, is_lapse=0, is_false_start=1, is_omission=0,
                               meta={"kind": "no_stimulus"})]
            self.feedback = Feedback("FS", fb_until)
            if self.config.restart_isi_on_false_start:
                self._schedule_isi(t)
            return out
        return []


# ---------------------------------------------------------------------------
# Session plan and runner
# ---------------------------------------------------------------------------
@dataclass
class Phase:
    kind: str  # "sync_begin" | "rest_eyes_open" | "rest_eyes_closed" | "pvt" | "sync_end"
    duration_s: float
    instruction: str = ""


REST_TEXT = {
    "rest_eyes_open": "REST - EYES OPEN\nLook at the cross. Relax. Do not talk.\n\n+",
    "rest_eyes_closed": "REST - EYES CLOSED\nClose your eyes until you hear/see the end.",
}
SYNC_TEXT = ("SYNC\nPress M, then blink firmly ONCE.\n"
             "Repeat 3 times, about 5 s apart. Then wait.")
PVT_TEXT = ("PVT\nPress SPACE as soon as the counter appears.\n"
            "Do not press before it appears.\nStarting...")
TIMED_PHASES = ("sync_begin", "rest_eyes_open", "rest_eyes_closed", "sync_end")


def build_plan(pvt_s: float, rest_open_s: float = 0.0,
               rest_closed_s: float = 0.0, sync_s: float = 0.0) -> list[Phase]:
    """Session order: sync -> rest eyes open -> rest eyes closed -> PVT -> sync."""
    plan: list[Phase] = []
    if sync_s > 0:
        plan.append(Phase("sync_begin", sync_s, SYNC_TEXT))
    if rest_open_s > 0:
        plan.append(Phase("rest_eyes_open", rest_open_s, REST_TEXT["rest_eyes_open"]))
    if rest_closed_s > 0:
        plan.append(Phase("rest_eyes_closed", rest_closed_s, REST_TEXT["rest_eyes_closed"]))
    plan.append(Phase("pvt", pvt_s, PVT_TEXT))
    if sync_s > 0:
        plan.append(Phase("sync_end", sync_s, SYNC_TEXT))
    return plan


class UI(Protocol):
    def show_text(self, text: str) -> None: ...
    def show_counter(self, ms: int) -> None: ...
    def clear(self) -> None: ...
    def poll_key(self, timeout_s: float) -> Optional[tuple[str, tuple[int, int]]]:
        """Return (key, (t_mono_ns, t_unix_ns)) read right after the key arrived."""
    def close(self) -> None: ...


class EventWriter:
    """Append-only CSV writer; flushes every row so a crash keeps data."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(self.path, "w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._fh, fieldnames=CSV_COLUMNS)
        self._writer.writeheader()
        self.rows = 0

    def write(self, rows: Iterable[dict]) -> None:
        for row in rows:
            self._writer.writerow({k: ("" if row.get(k) is None else row.get(k))
                                   for k in CSV_COLUMNS})
            self.rows += 1
        self._fh.flush()

    def close(self) -> None:
        self._fh.close()


def _simple_event(session_id: str, now: tuple[int, int], event_type: str,
                  value=None, meta: Optional[dict] = None) -> dict:
    return {
        "schema": EVENTS_SCHEMA, "session_id": session_id,
        "t_mono_ns": int(now[0]), "t_unix_ms": int(now[1] // NS_PER_MS),
        "event_type": event_type, "value": value,
        "meta_json": json.dumps(meta, sort_keys=True) if meta else None,
        "t_unix_ns": int(now[1]), "trial": None, "rt_ms": None,
        "is_lapse": None, "is_false_start": None, "is_omission": None,
    }


def run_session(plan: list[Phase], config: PVTConfig, ui: UI, writer: EventWriter,
                clock: Clock, session_id: str = "", poll_s: float = 0.001,
                counter_refresh_s: float = 0.016) -> dict:
    """Run rest phases and the PVT block; returns a small summary dict."""
    emit = writer.write
    emit([_simple_event(session_id, clock.now(), "session_start",
                        meta={"phases": [asdict(p) | {"instruction": None} for p in plan]})])
    aborted = False
    engine: Optional[PVTEngine] = None
    try:
        for phase in plan:
            if phase.kind in TIMED_PHASES:
                is_rest = phase.kind.startswith("rest_")
                ui.show_text(phase.instruction)
                t0 = clock.now()
                # Rest phases use the C1c start/end event types; sync phases
                # (no dedicated C1c type) are bracketed by boundary markers.
                emit([_simple_event(session_id, t0, f"{phase.kind}_start", phase.duration_s)
                      if is_rest else
                      _simple_event(session_id, t0, "marker",
                                    meta={"phase": phase.kind, "boundary": "begin"})])
                end_ns = t0[0] + round(phase.duration_s * NS_PER_S)
                while clock.now()[0] < end_ns:
                    got = ui.poll_key(poll_s)
                    if got:
                        key, t_key = got
                        if key in ("q", "escape"):
                            aborted = True
                            break
                        if key == "m":
                            emit([_simple_event(session_id, t_key, "marker", value=1.0,
                                                meta={"source": "key_m", "phase": phase.kind})])
                t1 = clock.now()
                end_meta = {"aborted": True} if aborted else None
                emit([_simple_event(session_id, t1, f"{phase.kind}_end", meta=end_meta)
                      if is_rest else
                      _simple_event(session_id, t1, "marker",
                                    meta={"phase": phase.kind, "boundary": "end",
                                          **(end_meta or {})})])
                if aborted:
                    break
            elif phase.kind == "pvt":
                cfg = PVTConfig(**{**asdict(config), "duration_s": phase.duration_s})
                engine = PVTEngine(cfg, clock=clock, session_id=session_id)
                ui.show_text(phase.instruction)
                emit(engine.start())
                last_draw_ns = 0
                shown = None
                while not engine.done:
                    emit(engine.tick())
                    t = clock.now()[0]
                    if engine.stimulus_on:
                        if shown != "counter" or t - last_draw_ns >= counter_refresh_s * NS_PER_S:
                            ui.show_counter(engine.counter_ms(t))
                            last_draw_ns, shown = t, "counter"
                    else:
                        fb = engine.feedback_text(t)
                        want = ("fb", fb) if fb else ("blank", None)
                        if shown != want:
                            ui.show_text(fb) if fb else ui.clear()
                            shown = want
                    got = ui.poll_key(poll_s)
                    if got:
                        key, t_key = got
                        if key == "space":
                            emit(engine.press(t_key))
                        elif key == "m":
                            emit([_simple_event(session_id, t_key, "marker", value=1.0,
                                                meta={"source": "key_m", "phase": "pvt"})])
                        elif key in ("q", "escape"):
                            aborted = True
                            emit(engine._finish(t_key))
                            break
                if aborted:
                    break
            else:
                raise ValueError(f"unknown phase kind {phase.kind!r}")
    finally:
        emit([_simple_event(session_id, clock.now(), "session_end",
                            meta={"aborted": aborted})])
        ui.show_text("END - thank you" if not aborted else "ABORTED")
    return summarize(engine.events if engine else [], aborted=aborted)


def summarize(events: list[dict], aborted: bool = False) -> dict:
    rts = [e["rt_ms"] for e in events if e["event_type"] == "pvt_response"]
    n_stim = sum(e["event_type"] == "pvt_stimulus" for e in events)
    n_fs = sum(e["event_type"] == "pvt_false_start" for e in events)
    n_om = sum(e["event_type"] == "pvt_omission" for e in events)
    n_lapse = sum(1 for e in events if e.get("is_lapse") == 1)
    rts_sorted = sorted(rts)
    median = None
    if rts_sorted:
        mid = len(rts_sorted) // 2
        median = (rts_sorted[mid] if len(rts_sorted) % 2
                  else (rts_sorted[mid - 1] + rts_sorted[mid]) / 2)
    speed = (sum(1000.0 / r for r in rts) / len(rts)) if rts else None
    return {"aborted": aborted, "n_stimuli": n_stim, "n_responses": len(rts),
            "n_false_starts": n_fs, "n_omissions": n_om, "n_lapses": n_lapse,
            "median_rt_ms": median, "mean_speed_1_per_s": speed}


# ---------------------------------------------------------------------------
# UIs
# ---------------------------------------------------------------------------
class SimulatedUI:
    """Headless UI driven by a FakeClock and a responder function.

    ``responder(trial_index) -> rt_ms or None`` (None = no response).
    Also used by ``--simulate`` to produce a sample CSV without a person.
    """

    def __init__(self, clock: FakeClock, responder: Callable[[int], Optional[float]]) -> None:
        self.clock = clock
        self.responder = responder
        self._stim_count = 0
        self._pending_press_ns: Optional[int] = None
        self._counter_visible = False
        self.texts: list[str] = []

    def show_text(self, text: str) -> None:
        # Stimulus no longer on screen (feedback, timeout, phase text).
        self._counter_visible = False
        self._pending_press_ns = None
        self.texts.append(text)

    def clear(self) -> None:
        self._counter_visible = False
        self._pending_press_ns = None

    def show_counter(self, ms: int) -> None:
        if not self._counter_visible:
            self._counter_visible = True
            self._stim_count += 1
            rt = self.responder(self._stim_count)
            self._pending_press_ns = (None if rt is None
                                      else self.clock.t_mono_ns + round(rt * NS_PER_MS))

    def poll_key(self, timeout_s: float):
        step = round(timeout_s * NS_PER_S)
        if (self._pending_press_ns is not None and
                self._pending_press_ns <= self.clock.t_mono_ns + step):
            self.clock.set_mono_ns(max(self._pending_press_ns, self.clock.t_mono_ns))
            self._pending_press_ns = None
            self._counter_visible = False
            return "space", self.clock.now()
        self.clock.advance_ns(step)
        return None

    def close(self) -> None:
        pass


class TerminalUI:
    """Raw-mode terminal UI (POSIX termios/select or Windows msvcrt)."""

    def __init__(self, clock: Clock) -> None:
        self.clock = clock
        self._win = os.name == "nt"
        self._old = None
        if not self._win:
            import termios
            import tty
            self._termios = termios
            self._fd = sys.stdin.fileno()
            self._old = termios.tcgetattr(self._fd)
            tty.setcbreak(self._fd)
        sys.stdout.write("\x1b[?25l")  # hide cursor
        self._last = ""

    def _line(self, text: str) -> None:
        sys.stdout.write("\x1b[2J\x1b[H" + text + "\n")
        sys.stdout.flush()

    def show_text(self, text: str) -> None:
        self._line(text)

    def clear(self) -> None:
        self._line("")

    def show_counter(self, ms: int) -> None:
        sys.stdout.write(f"\r\x1b[2K   {ms:5d} ms")
        sys.stdout.flush()

    def _decode(self, ch: str) -> str:
        if ch == " ":
            return "space"
        if ch == "\x1b":
            return "escape"
        return ch.lower()

    def poll_key(self, timeout_s: float):
        if self._win:
            import msvcrt
            deadline = time.monotonic() + timeout_s
            while True:
                if msvcrt.kbhit():
                    ch = msvcrt.getwch()
                    stamp = self.clock.now()
                    return self._decode(ch), stamp
                if time.monotonic() >= deadline:
                    return None
                time.sleep(0.0005)
        import select
        ready, _, _ = select.select([sys.stdin], [], [], timeout_s)
        if ready:
            ch = os.read(self._fd, 1).decode(errors="ignore")
            stamp = self.clock.now()
            return self._decode(ch), stamp
        return None

    def close(self) -> None:
        sys.stdout.write("\x1b[?25h\n")
        sys.stdout.flush()
        if self._old is not None:
            self._termios.tcsetattr(self._fd, self._termios.TCSADRAIN, self._old)


class TkUI:
    """Full-screen tkinter window; key events are timestamped in the callback."""

    def __init__(self, clock: Clock, fullscreen: bool = True) -> None:
        import tkinter as tk
        self.clock = clock
        self.root = tk.Tk()
        self.root.title("PVT")
        self.root.configure(bg="black")
        if fullscreen:
            self.root.attributes("-fullscreen", True)
        self.label = tk.Label(self.root, text="", fg="#ffcc00", bg="black",
                              font=("Courier", 64, "bold"), justify="center")
        self.label.pack(expand=True, fill="both")
        self._keys: list[tuple[str, tuple[int, int]]] = []
        self.root.bind("<KeyPress>", self._on_key)
        self.root.focus_force()
        self.root.update()

    def _on_key(self, event) -> None:
        stamp = self.clock.now()
        sym = (event.keysym or "").lower()
        self._keys.append(("space" if sym == "space" else sym, stamp))

    def show_text(self, text: str) -> None:
        self.label.configure(text=text, font=("Courier", 28, "bold"))
        self.root.update()

    def clear(self) -> None:
        self.label.configure(text="")
        self.root.update()

    def show_counter(self, ms: int) -> None:
        self.label.configure(text=f"{ms}", font=("Courier", 96, "bold"))
        self.root.update()

    def poll_key(self, timeout_s: float):
        deadline = time.monotonic() + timeout_s
        while True:
            self.root.update()
            if self._keys:
                return self._keys.pop(0)
            if time.monotonic() >= deadline:
                return None
            time.sleep(0.0005)

    def close(self) -> None:
        try:
            self.root.destroy()
        except Exception:
            pass


def tkinter_available() -> bool:
    try:
        import tkinter  # noqa: F401
    except Exception:
        return False
    if os.name != "nt" and sys.platform != "darwin" and not os.environ.get("DISPLAY") \
            and not os.environ.get("WAYLAND_DISPLAY"):
        return False
    return True


# ---------------------------------------------------------------------------
# Metadata sidecar
# ---------------------------------------------------------------------------
def clock_report() -> dict:
    out = {}
    for name in ("monotonic", "time"):
        info = time.get_clock_info(name)
        out[name] = {"implementation": info.implementation,
                     "resolution_s": info.resolution,
                     "monotonic": info.monotonic, "adjustable": info.adjustable}
    return out


def build_meta(session_id: str, participant_id: str, config: PVTConfig,
               plan: list[Phase], t0: tuple[int, int], ui_name: str) -> dict:
    return {
        "schema": META_SCHEMA,
        "participant_id": participant_id,
        "session_id": session_id,
        "ui": ui_name,
        "config": asdict(config),
        "plan": [{"kind": p.kind, "duration_s": p.duration_s} for p in plan],
        "clock": {"t0_mono_ns": t0[0], "t0_unix_ms": t0[1] // NS_PER_MS,
                  "host_hash": hashlib.sha256(socket.gethostname().encode()).hexdigest()[:8],
                  "clocks": clock_report()},
        "software": {"python": platform.python_version(),
                     "platform": platform.platform(terse=True)},
        "latency_note": "keyboard and display latency not measured",
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Minimal PVT (Basner & Dinges 2011 parameters).")
    p.add_argument("--participant", default="P00", help="pseudonymous participant_id (e.g. P01)")
    p.add_argument("--session-id", default=None,
                   help="<participant_id>_S<NNN>_<YYYYMMDD>; default P00_S999_<today UTC>")
    p.add_argument("--out-dir", default=None, help="default: data/raw/<participant_id>/")
    p.add_argument("--duration-s", type=float, default=600.0)
    p.add_argument("--isi-min-s", type=float, default=2.0)
    p.add_argument("--isi-max-s", type=float, default=10.0)
    p.add_argument("--isi-step-s", type=float, default=1.0, help="0 = continuous uniform ISI")
    p.add_argument("--lapse-ms", type=float, default=500.0)
    p.add_argument("--false-start-ms", type=float, default=100.0)
    p.add_argument("--timeout-ms", type=float, default=30_000.0)
    p.add_argument("--rest-open-s", type=float, default=0.0)
    p.add_argument("--rest-closed-s", type=float, default=0.0)
    p.add_argument("--sync-s", type=float, default=0.0,
                   help="sync phase (M key + blink) at start and end of the session")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--ui", choices=["auto", "tk", "terminal"], default="auto")
    p.add_argument("--windowed", action="store_true", help="tk: do not go full screen")
    p.add_argument("--simulate", action="store_true",
                   help="headless run with a fake clock and synthetic responses (no person)")
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    session_id = args.session_id or f"{args.participant}_S999_{time.strftime('%Y%m%d', time.gmtime())}"
    out_dir = Path(args.out_dir) if args.out_dir else Path("data") / "raw" / args.participant
    config = PVTConfig(duration_s=args.duration_s, isi_min_s=args.isi_min_s,
                       isi_max_s=args.isi_max_s, isi_step_s=args.isi_step_s,
                       lapse_ms=args.lapse_ms, false_start_ms=args.false_start_ms,
                       timeout_ms=args.timeout_ms, seed=args.seed)
    config.validate()
    plan = build_plan(args.duration_s, args.rest_open_s, args.rest_closed_s, args.sync_s)

    if args.simulate:
        clock: Clock = FakeClock()
        sim_rng = random.Random(args.seed if args.seed is not None else 0)
        ui: UI = SimulatedUI(clock, lambda _i: max(150.0, sim_rng.gauss(300, 60)))
        ui_name = "simulated"
        poll_s = 0.002
    else:
        clock = SystemClock()
        use_tk = args.ui == "tk" or (args.ui == "auto" and tkinter_available())
        ui = TkUI(clock, fullscreen=not args.windowed) if use_tk else TerminalUI(clock)
        ui_name = "tk" if use_tk else "terminal"
        poll_s = 0.001

    events_path = out_dir / f"{session_id}_events.csv"
    meta_path = out_dir / f"{session_id}_pvt_meta.json"
    writer = EventWriter(events_path)
    t0 = clock.now()
    meta = build_meta(session_id, args.participant, config, plan, t0, ui_name)
    try:
        summary = run_session(plan, config, ui, writer, clock, session_id=session_id,
                              poll_s=poll_s)
    finally:
        writer.close()
        ui.close()
    meta["summary"] = summary
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps({"events_csv": str(events_path), "meta_json": str(meta_path),
                      **summary}, indent=2))
    res = meta["clock"]["clocks"]["monotonic"]["resolution_s"]
    if res > 0.001:
        print(f"WARNING: monotonic clock resolution {res * 1000:.2f} ms > 1 ms; "
              "RTs are quantised. Use Python >= 3.13 on Windows.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
