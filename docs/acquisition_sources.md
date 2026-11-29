# Acquisition sources

> **DRAFT — to be rewritten by the authors.**

The gateway selects its input with `source.type` in `config/config.yaml`
(or `--source` on the command line). The default, `csv_features`, is the
existing replay of `data/cog_bci_pvt_features.csv` through `StreamSimulator`
and is unchanged.

The three ThinkGear sources produce a ThinkGear byte stream that goes through
the same parser (`src/thinkgear/parser.py`, written from the public NeuroSky
*ThinkGear Serial Stream Guide*) and the same window assembler. One window is
emitted per 1 Hz device frame (anchored on the 0x83 ASIC packet; replay: one per row)
and carries the last `window_seconds` (default 2 s) of raw samples.

| `source.type` | Bytes come from | RAW 512 Hz | POOR_SIGNAL | Notes |
|---|---|---|---|---|
| `csv_features` | COG-BCI feature CSV (not ThinkGear) | no | no | default demo, model applicable |
| `replay` | BrainLink app export (CSV/XLSX, 1 Hz), re-packed as valid packets | no | **absent (`None`)** | header aliases configurable |
| `synthetic` | `SyntheticSignal`: 1/f noise, ~10 Hz alpha when eyes closed, blinks, EMG bursts, contact loss | yes | 0, or 200 during contact loss | ground truth of every artefact |
| `serial` | serial / Bluetooth SPP port (pyserial, lazy import) | yes | from device | backoff 1, 2, 4, 8 s; new `segment_id` per reconnection |

## Replay of app exports

* Logical fields: `delta, theta, low_alpha, high_alpha, low_beta, high_beta,
  low_gamma, mid_gamma, attention, meditation, timestamp`. Headers are matched
  case-, space- and punctuation-insensitively; the real BrainLink header names
  are not known yet, so add them under `source.replay.column_aliases`.
* The exports have no POOR_SIGNAL. No `0x02` row is emitted, and every window
  has `poor_signal: null`, `contact_quality: null`,
  `poor_signal_status: "absent_in_source"`. It is never replaced by 0.
* `0x83` needs all 8 bands; a row with a missing band is sent without `0x83`
  (window bands `null`). Values outside uint24 / 0-100 are clamped and counted.
* Rhythm: deltas of the time column when it parses, otherwise
  `sample_interval_seconds`; divided by `speed` (`0` = no waiting).

## Synthetic stream

`SyntheticThinkGearSource.ground_truth_events` (also `ground_truth_frame()`)
lists `eyes_closed`, `blink`, `emg` and `contact_loss` intervals in continuous
sample indices; each window also has `artifact_truth`
(`eyes_closed_frac`, `emg_frac`, `contact_loss_frac`, `blink_onsets`). Use
them only to score a quality filter, never as its input. POOR_SIGNAL does not
reveal blinks or EMG. Amplitudes are plausible guesses in ADC counts, not
calibrated against a recording.

## Window fields added by ThinkGear sources

`source_type`, `feature_space` (`tgam_asic_fp1`), `feature_units`
(`asic_arbitrary`), `poor_signal`, `poor_signal_status`, `attention`,
`meditation`, `heart_rate_bpm`, `rr_ms`, `asic_<band>` (8), `segment_id`,
`t_mono_ns`, `t_arrival_mono_ns`, `sample_idx_start/end`, `n_raw_samples`,
`n_raw_samples_frame`, `fs_measured_hz`, `raw_fs_hz`, `raw_counts`
(int16 array, in-process only, never published), `model_features_missing`,
parser counters. `imu_motion`, `blink_count`, `emg_power` are `null`
(not measured); the gateway does not pass `null` quality inputs to the
quality gate and logs which ones are missing.

## Known incompatibility with the shipped model

The vigilance model was trained on COG-BCI multi-channel PSD features
(frontal/central/posterior band powers, channel standard deviations, alpha
trend, V^2/Hz). A single frontal TGAM channel gives ASIC band powers in
arbitrary units. ThinkGear windows fill `raw_delta`, `raw_theta`,
`raw_alpha` (low+high alpha), `raw_beta` (low+high beta), the two ratios and
`total_band_power` from ASIC values, and leave the other 15 model features
`null`. The gateway therefore marks these windows as indeterminate
("Vigilance model not applicable to feature space 'tgam_asic_fp1'") and
produces no P(drop). This is intentional: a model for the TGAM feature space
has to be trained separately.

## Switching to the headband (Monday)

1. Pair the headband; find the port: Linux `/dev/rfcomm0` (after
   `rfcomm bind`), macOS `ls /dev/cu.*` (e.g. `/dev/cu.BrainLink_Lite`),
   Windows the outgoing COM port in Bluetooth settings.
2. Either set in `config/config.yaml`:

   ```yaml
   source:
     type: serial
     serial: {port: /dev/cu.BrainLink_Lite, baudrate: 57600}
   ```

   or run:

   ```bash
   python src/gateway_main.py --source serial --port /dev/cu.BrainLink_Lite --baud 57600
   ```

3. If no valid packets arrive (`ThinkGear parser stats` at shutdown show
   `packets_ok: 0`), retry with `--baud 115200` (the value used in
   Macrotellect's Python example for BrainLink Pro). On a Bluetooth SPP
   virtual port the nominal baud is usually ignored; this is unverified.

## Sources

* NeuroSky, *ThinkGear Serial Stream Guide*:
  https://cdn.hackaday.io/files/11146476870464/ThinkGearSerialStreamGuide.pdf
  (packet format, checksum, codes, band edges, 57,600 baud for 16-bit raw).
* Macrotellect BrainLinkParser-Python (115,200 baud in its example):
  https://github.com/Macrotellect/BrainLinkParser-Python
