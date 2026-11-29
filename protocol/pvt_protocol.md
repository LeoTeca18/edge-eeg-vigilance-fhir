# PVT session protocol — BrainLink n-of-1 collection (Mon 30/11/2026)

Operational checklist. Owner of the protocol: Guilherme (decides who collects and when). Tool: `tools/pvt.py`. Product framing: wellness/performance only, with no diagnostic or therapeutic claim. Wording: "vigilance", "reaction time", "suggested pause", "frontal physiological signal".

## 0. Preconditions (no session without all of these)

- [ ] Signed consent form (handled by the privacy owner). Pseudonymous `participant_id` (P01, P02, …); the name↔ID table stays off the repository.
- [ ] No clinical questions asked or recorded. Context is recorded as wellness only: hours slept last night, time of last caffeine, clock time of the session.
- [ ] **One host computer** runs both the BrainLink capture and `tools/pvt.py`. Running the PVT on a second machine is not allowed: the clocks are not comparable.
- [ ] Python ≥ 3.10 on that host. The Python docs state that `time.monotonic()` is "the same for all processes" (changed in 3.5; on macOS from 3.10), so capture and PVT can be separate processes on the same host. Source: https://docs.python.org/3/library/time.html#time.monotonic
- [ ] `*_pvt_meta.json → clock.clocks.monotonic.resolution_s` ≤ 0.001. The tool prints a WARNING otherwise. INFERENCE (confidence medium): older Python versions on Windows used a ~15.6 ms tick; current docs list `QueryPerformanceCounter` as the Windows source.
- [ ] Laptop on mains power, notifications/updates off, other heavy apps closed, Bluetooth paired, keyboard (not touchpad) for responses.
- [ ] Dry run without a person: `python tools/pvt.py --simulate --duration-s 120 --out-dir /tmp/pvt_dry` → about 19 stimuli.

## 1. PVT parameters

Source: Basner M, Dinges DF. Maximizing sensitivity of the psychomotor vigilance test (PVT) to sleep loss. *SLEEP* 2011;34(5):581–591. doi:[10.1093/sleep/34.5.581](https://doi.org/10.1093/sleep/34.5.581), Table 3 (p. 586) and Methods (pp. 584–585); PDF: https://www.med.upenn.edu/uep/assets/user-content/documents/Basner2011-MaximizingsensitivtyofthePVTtosleeploss.pdf

| parameter | value | in `tools/pvt.py` | source |
|---|---|---|---|
| duration | 10 min; the test stops with the last response after 10 min | `--duration-s 600`; no new stimulus after 600 s | Basner 2011, Table 3 |
| stimulus | visual millisecond counter | counter in ms (tk window or terminal) | Table 3 |
| ISI | 2–10 s, from the last response to the next stimulus; full seconds drawn at random | `--isi-min-s 2 --isi-max-s 10 --isi-step-s 1` | Table 3 + footnote |
| feedback | RT shown for 1 s | `feedback_s = 1.0` | Table 3 |
| false start | response without a stimulus, or RT < 100 ms; shown as "FS" | `--false-start-ms 100`; event `pvt_false_start` | Table 3; Methods |
| lapse | RT ≥ 500 ms | `--lapse-ms 500`; `is_lapse = 1` | Table 3; Methods |
| timeout | 30,000 ms without a response; counted as a lapse | `--timeout-ms 30000`; event `pvt_omission` | Table 3 |
| ISI after a false start | not specified in the source | new ISI drawn from the press (design choice, `restart_isi_on_false_start`) | — |
| primary outcomes | response speed (mean 1/RT) and lapses; mean/median RT "should be avoided as primary measures" | `summary.mean_speed_1_per_s`, `n_lapses` | Basner 2011, abstract and Conclusions |

Expected count: 10 min at a mean ISI of 6 s + RT gives about 90–100 stimuli. Five simulated 10-min runs gave 81–99. COG-BCI uses a fixed 90 trials for "roughly 10 minutes" (Hinss et al., *Sci Data* 2023;10:85, doi:[10.1038/s41597-022-01898-y](https://doi.org/10.1038/s41597-022-01898-y)).

Not measured: keyboard and display latency. INFERENCE (confidence medium): tens of ms, roughly constant within a session. It is acceptable for within-session comparisons, but not for comparing absolute RTs across machines.

## 2. Session sequence (≈ 25 min wall clock; ≈ 15 min recorded task)

Command (one call writes every event of the session on the same clock):

```
python tools/pvt.py --participant P01 --session-id P01_S100_20261130 \
  --sync-s 20 --rest-open-s 120 --rest-closed-s 120 --duration-s 600
```

Output: `data/raw/P01/P01_S100_20261130_events.csv` (C1c columns plus `t_unix_ns, trial, rt_ms, is_lapse, is_false_start, is_omission`) and `..._pvt_meta.json`. `data/` is git-ignored.

| T (min) | step | events written | operator checks |
|---|---|---|---|
| −15 | start the capture (a01 tool) on the same host; confirm raw stream ~512 Hz | (capture files C1a/C1b) | sample rate stable; `segment_id` = 0 |
| −8 | write down context: sleep h, last caffeine (clock time), session clock time | — | no clinical questions |
| −6 | place the headband; Fp1 contact on clean, dry skin; hair off the sensor | — | `poor_signal = 0` for **30 s in a row** |
| −2 | read the instructions: respond with SPACE as soon as the counter appears; do not anticipate; stay still; no talking | — | participant repeats the rule back |
| 0:00 | **sync (begin), 20 s**: press M, then blink firmly once; 3×, ~5 s apart | `marker` (boundary begin/end; `value = 1` per key press) | 3 key markers logged |
| 0:20 | **rest, eyes open, 2 min**: look at the cross | `rest_eyes_open_start/_end` | no movement or talking |
| 2:20 | **rest, eyes closed, 2 min** | `rest_eyes_closed_start/_end` | operator watches for movement |
| 4:20 | **PVT, 10 min** | `pvt_block_start`, `pvt_stimulus`, `pvt_response`, `pvt_false_start`, `pvt_omission`, `pvt_block_end` | do not talk to the participant; note any interruption with the time |
| ~14:30 | **sync (end), 20 s**: M + blink, 3× | `marker` | checks drift and segment breaks between start and end |
| ~15:00 | `session_end`; stop the capture **after** the PVT tool has exited | `session_end` | files present; summary printed |

Blocks:
- Calibration session (above, PVT 10 min). This is the source of `rt_p80_calib` for the `y_drop` label (contract C2).
- Optional blind-test session (Guilherme decides whether it fits): same opening and `--duration-s 1200` (20 min), model in `mode = "blind"` (alerts logged, never shown). Rationale: lapses become more likely with time on task. Basner 2011, p. 582: "Performance on the PVT deteriorates faster in sleep deprived than in alert subjects with time on task."
- Abort key Q/ESC: it is logged (`aborted: true`). An aborted session is kept but excluded from H1.

## 3. Event synchronisation with the EEG

- Both streams carry `t_mono_ns = time.monotonic_ns()` from the same host. Alignment is direct (no offset estimation): a PVT stimulus at `t_s` is paired with the last C2 window whose `t_end ≤ t_s`.
- `t_unix_ms` / `t_unix_ns` (`time.time_ns()`) are for human-readable times only. Never align on them: the wall clock can be adjusted during the session (Python docs, `time.time()`).
- `pvt_meta.json` records `t0_mono_ns`, `t0_unix_ms`, the clock implementation and its resolution, and `host_hash`. The capture's C1d must have the same `host_hash` (`pvt_same_host: true`).
- Sync markers (M key + blink) test gross alignment: wrong file, wrong segment, reconnect gaps. They do not test millisecond precision. Human key-to-blink delay adds variable lag (INFERENCE: ~100s of ms, confidence medium). Expected: one blink peak in Fp1 within 0–1.5 s after each M marker, at both the begin and end sync. Millisecond alignment rests on the shared clock, not on blinks.
- Reconnects: every `segment_id` change inside the PVT block is reported. Windows that overlap a gap get `gap_flag = true` (C2) and no label.

## 4. Quality criteria (decide after the session, before any model output is opened)

| criterion | pass | if it fails |
|---|---|---|
| clock | `resolution_s ≤ 0.001`, same `host_hash` in PVT meta and capture meta | session unusable for trial-level labels |
| stimulus count (10 min) | 80–105 | check the duration/ISI flags and whether the tool hung |
| false starts | ≤ 10 % of stimuli (INFERENCE threshold, confidence low) | instructions misunderstood; repeat the instructions; keep the data, flag the session |
| omissions (30 s timeouts) | 0 expected when rested | keep; check the operator notes (asleep? left?) |
| contact during PVT | `poor_signal = 0` in ≥ 90 % of PVT windows (INFERENCE threshold, confidence low) | trial labels only on `quality_ok` windows; report the coverage |
| sample rate | `fs_measured_hz` within ±1 % of 512 (INFERENCE, confidence low) | report; check Bluetooth/host load |
| sync markers | blink peak after each of the 6 key markers | inspect alignment manually before labelling |
| alpha check (rest) | relative alpha 8–13 Hz higher with eyes closed than with eyes open at Fp1 | `iaf_hz = NaN` (allowed by C2); does not invalidate the PVT |

Alpha check basis: eyes-open vs eyes-closed rest reduced across-scalp mean alpha, with no topographic change in the alpha effect (Barry et al., *Clin Neurophysiol* 2007;118:2765–2773, doi:[10.1016/j.clinph.2007.07.028](https://doi.org/10.1016/j.clinph.2007.07.028); 28 students, multi-channel lab EEG, abstract). Whether a single dry frontal electrode shows it reliably: INFERENCE (confidence medium-low). Eye movements and blinks dominate Fp1 when the eyes are open.

## 5. Labels (contract C2, applied offline)

- `y_lapse = 1` if RT ≥ 500 ms or omission. `y_drop = 1` if `y_lapse = 1` or RT ≥ `rt_p80_calib` (80th percentile of RT in the calibration session of the same person). False start → `y_drop = NA`. Windows without a paired stimulus → `y_drop = NA`.
- Single-session caveat: if calibration and test are the same session, `rt_p80_calib` comes from the data being labelled. This is declared in the report; it does not use EEG, so it does not leak features.
- Before labelling: `python tools/check_labels.py <per-trial table>` (exit 0). With one session it checks nothing across sessions; it becomes meaningful as soon as two or more sessions exist.
- Freeze hypotheses and analysis in a commit **before** opening model output from the blind session. The commit hash and time are the pre-registration.

## 6. What a single n-of-1 session supports

> DRAFT — to be rewritten by the authors.

| can state (with numbers) | cannot state |
|---|---|
| The pipeline ran end to end on a live BrainLink with a PVT on the same clock (timing figures from `pvt_meta.json`, sync-marker check) | anything about other people, students in general, or "users" |
| This person's PVT summary in this session: n stimuli, mean 1/RT, lapses, false starts, change over time on task (1-min bins; first vs last 5 min) | that the device or model "measures attention", "brain activity" or "fatigue" |
| Whether pre-stimulus window features discriminated `y_drop` trials better than a time-on-task baseline **in this session** (AUROC with a circular-shift permutation test, because trials are autocorrelated) | any clinical meaning: no diagnosis, condition, treatment, or ADHD statement |
| Whether blind alerts fell closer to lapses than random alerts at the same rate (within 30 s), for this session | that pausing when alerted improves performance (alerts were blind, nothing was tested) |
| Data-quality coverage (share of `quality_ok` windows, reconnects) | test–retest reliability or day-to-day stability (one session) |
| The COG-BCI-trained model is a pipeline placeholder until the label defect is fixed (`docs/label_audit.md`) | any accuracy figure from the COG-BCI model, or comparison with other products or published systems |

Power note (INFERENCE, confidence medium): a rested person may have very few lapses in 10 min, so AUROC on `y_lapse` alone can be undefined or unstable. That is why `y_drop` (p80) is the primary label and the optional 20-min block exists. Report the number of positive trials next to every metric.
