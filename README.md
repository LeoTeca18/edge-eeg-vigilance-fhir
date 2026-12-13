# Edge-First EEG Vigilance Architecture

> **Vigilance-Drop Detection via Single-Channel Consumer EEG, Edge Inference, and HL7 FHIR R4 Interoperability** — research question of the seminar; the pipeline is the result, while the vigilance model is **not validated** (see *AI (Edge Inference) Component*). Wellness research prototype, not a medical device.  
> *Academic Context:* Master's in Applied Computing — UNISINOS (Applied Computing in Healthcare).

---

## Overview

This repository provides an end-to-end edge-computing pipeline (**BrainPause**) that processes, in real time, the frontal signal of a single-channel consumer EEG device (e.g., NeuroSky TGAM / BrainLink). The system ingests telemetry at 1 Hz (or 512 Hz raw ThinkGear streams), evaluates signal quality, mitigates alarm fatigue through stateful decision rules, persists observations locally in an offline-first SQLite store, serialises events as standardized **HL7 FHIR R4/R4B Observations**, and streams them via **MQTT** to an interactive **Streamlit** dashboard.

```text
┌─────────────────────────────────────────────────────────────────────────┐
│ 1. ACQUISITION      COG-BCI CSV Replay │ BrainLink Replay               │
│                     Synthetic 512 Hz   │ Live ThinkGear Serial (SPP)    │
├─────────────────────────────────────────────────────────────────────────┤
│ 2. EDGE GATEWAY     Quality Gate & Raw Artifact Filter                  │
│                     Local Predictor + Stateful Decision Engine          │
│                     LGPD Pseudonymisation + Offline-First SQLite Store  │
├─────────────────────────────────────────────────────────────────────────┤
│ 3. INTEROPERABILITY HL7 FHIR R4/R4B Observations, Device & CodeSystem   │
│                     MQTT Broker (Mosquitto / amqtt) + CSV Subscriber    │
├─────────────────────────────────────────────────────────────────────────┤
│ 4. PRESENTATION     Streamlit Wellness Dashboard & Plotly Timeline      │
│                     Fixed Provenance Band + Privacy-Filtered Inspector  │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## Key Features

- **Edge-First & Offline-First Processing:** Sub-second local decision making with no mandatory cloud dependency. Every FHIR Observation is persisted to a local SQLite database (`src/local_store.py`) with per-run `(run_id, id)` keying before MQTT transmission, preserving unpublished records for retry and supporting LGPD erasure and retention policies.
- **Multi-Source Acquisition (`src/thinkgear/`):** Supports four acquisition modes via `source.type`: COG-BCI feature CSV replay (`csv_features`), BrainLink app CSV/XLSX replay re-packed as ThinkGear packets (`replay`), a 512 Hz synthetic raw EEG generator with ground-truth artifacts (`synthetic`), and live serial/Bluetooth SPP headbands (`serial`).
- **Two-Layer Signal Quality & No Data Loss:**
  - *Raw-Signal Artifact Detector (`src/raw_quality.py`):* Pure-function 512 Hz Fp1 check covering off-head (`POOR_SIGNAL = 200` or flat line), gaps, ADC clipping, poor signal, zeroed eSense, blink bursts, and EMG power (with per-participant rest calibration).
  - *Quality Gate (`src/quality_gate.py`):* Windows rejected due to noise or poor contact are never silently dropped — they are persisted as FHIR Observations with quality component `indeterminate` (`IND`) and numeric components carrying `dataAbsentReason: error`. When a source does not measure quality at all (COG-BCI replay, BrainLink app export), the quality component carries `dataAbsentReason: not-performed` instead of a silent "ok".
- **Alarm-Fatigue Mitigation (`src/decision_layer.py`):** Three-tier alert suppression measured in **signal time** (not window count, with automatic streak resets on unusable windows or timestamp gaps):
  - *Persistence:* 30 s sustained drop above threshold.
  - *Refractory Period:* 20-minute cooldown after a pause suggestion.
  - *Hourly Budget:* Maximum 2 pause suggestions per rolling hour.
- **Declared Provenance & HL7 FHIR R4/R4B Standard (`src/fhir_builder.py`, `fhir/`):** Every Observation declares whether it came from a live device (`device-live`), a recorded session replay (`session-replay`), or a simulated signal (`simulated`) in both `meta.tag` and `Observation.method`, backed by a formal provisional CodeSystem (`fhir/CodeSystem-brainpause.json`), LOINC codes for relative band power, and validated example resources (`fhir/examples/`).
- **Privacy by Design (LGPD, `src/privacy.py`):** Allow-listed opaque subject pseudonymisation (keyed HMAC-SHA256 via `BRAINPAUSE_PSEUDONYM_KEY`, with legacy fallback), HL7 `v3-Confidentiality#R` security labels on all resources, and `HTEST` tags on synthetic payloads.
- **Honest Live Visualization (`dashboard/`):** Decoupled pure view-model (`dashboard/view_model.py`) rendering a fixed provenance band (`LIVE DEVICE`, `REPLAY OF RECORDED SESSION`, `SIMULATED SIGNAL`) with the model disclaimer, an honest signal-quality chip, qualitative states (no raw probabilities or clinical wording), a calm dismissible pause prompt, and a FHIR JSON inspector that masks subject references.

---

## Architecture

The architecture consists of four logical layers (see diagram above):

1. **Acquisition Layer (`src/acquisition_base.py`, `src/simulator.py`, `src/thinkgear/`):** Selected by `source.type` in `config/config.yaml` (or `--source` on the CLI):
   - `csv_features` (default): replays the held-out COG-BCI feature CSV (`data/demo_replay_heldout.csv`) or, when `simulator.input_file` is `null`, runs the scripted synthetic window generator (`config/demo_decision_layer.yaml`).
   - `replay`: reads BrainLink app CSV/XLSX exports (1 Hz) with configurable column aliases and re-packs them into valid ThinkGear packets.
   - `synthetic`: generates a 512 Hz synthetic raw ThinkGear stream with 1/f background noise, eyes-closed alpha, blinks, EMG bursts, and contact loss plus ground-truth event labels.
   - `serial`: reads live ThinkGear packets from a serial / Bluetooth SPP port with exponential reconnection backoff and per-reconnection `segment_id`. See `docs/acquisition_sources.md`.
2. **Edge Gateway (`src/gateway_main.py`, `src/quality_gate.py`, `src/raw_quality.py`, `src/predictor.py`, `src/decision_layer.py`, `src/privacy.py`, `src/local_store.py`):** Runs on a lightweight edge device (Raspberry Pi, laptop, etc.). It pseudonymises subject IDs, audits/evaluates signal quality, runs local inference when compatible with the source feature space, applies the stateful decision engine, and commits every FHIR Observation to SQLite (`data/fhir_observations.db`) before publishing.
3. **Interoperability Layer (`src/fhir_builder.py`, `src/mqtt_client.py`, `fhir/`, `mqtt_subscriber.py`):** Builds HL7 FHIR R4/R4B `Observation` and `Device` resources using `fhir.resources.R4B`, tags provenance and confidentiality, and publishes JSON payloads to an MQTT broker. `mqtt_subscriber.py` provides a standalone CLI consumer that exports published observations to CSV.
4. **Presentation Layer (`dashboard/app_streamlit.py`, `dashboard/view_model.py`):** A Streamlit web app subscribes to the MQTT broker in a background thread and renders the provenance banner, connection status, signal-quality chip, dismissible pause prompt, qualitative session metrics, Plotly timeline, and privacy-filtered FHIR JSON inspector.

### AI (Edge Inference) Component

- **Model & Online Calibration (`src/predictor.py`):** The shipped model is a scikit-learn Random Forest trained on 22 multi-channel spectral features (frontal, central, and posterior regions, 1–30 Hz) from the COG-BCI PVT dataset (Hinss et al., 2023, CC BY 4.0), with online per-session z-score calibration over the first 10 windows (emitted as `calibrating`).
- **Held-Out Demo Artifact:** `config/config.yaml` pairs **`models/vigilance_model_heldout.joblib`** (trained without `sub-03` and `sub-23`, nested leave-one-participant-out threshold `0.581`) with **`data/demo_replay_heldout.csv`** so the default replay is strictly out-of-sample. `models/vigilance_model.joblib` (fitted on all participants) is retained only for comparison because replaying COG-BCI against it is in-sample.
- **Status: model not validated.** The audit of 28/11/2026 (`analysis/evaluate_model.py`, `docs/label_audit.md`, `docs/predictive-model-report.md`) discovered that:
  1. The behavioural reaction-time sequence in `data/cog_bci_pvt_features.csv` is identical across all 84 sessions.
  2. Two participants (`sub-17`, `sub-27`) are near-duplicate recordings (`r = 0.998`).
  3. Epochs in `data/train_cog_bci_binary.ipynb` were anchored on trigger `11` (trial/ISI start) instead of `13` (stimulus).
  - After merging `sub-17`/`sub-27` (27 participant groups), participant-wise CV yields **AUROC 0.512** [0.491, 0.538] vs. **0.629** for a linear time-on-task baseline (block permutation test `p = 0.134`; held-out replay AUROC **0.544**). Reproducible evaluation outputs live in `analysis/results/`.
- **Single-Channel Incompatibility:** The COG-BCI model does **not** apply to ThinkGear windows (single frontal Fp1 channel, ASIC arbitrary units). The gateway marks those windows with reason `"model not applicable"` without producing `P(drop)`, and the dashboard displays `"Signal received (no pause model)"`.
- **Edge Execution & Decision Layer:** Inference runs entirely locally on the edge gateway with sub-second latency; `P(drop)` feeds `AlertDecisionEngine`, which applies persistence, refractory, and hourly-budget rules.

### IoT Integration

- **MQTT Transport (`src/mqtt_client.py`):** Publishes FHIR R4 JSON observations to `study/{user_id}/eeg/observation` (configurable via `mqtt.topic_template`).
- **Broker Options:** Runs with Eclipse Mosquitto 2.0 (Docker with `mosquitto/mosquitto.conf` mounted on ports `1883` and `9001`), a hosted broker (TLS 1.3 + mTLS recommended for production), or pure-Python `amqtt` for lightweight local testing.
- **Consumers:** Both the Streamlit dashboard (`dashboard/app_streamlit.py`) and the CLI CSV exporter (`mqtt_subscriber.py`) subscribe to `study/+/eeg/observation` in real time.

---

## Quickstart

### Option 1: Docker Compose (Recommended)

Starts Mosquitto, the Edge Gateway, and the Streamlit dashboard on a shared bridge network:

```bash
docker compose up --build
```

> Uses the Compose v2 plugin (`docker compose`). The legacy standalone `docker-compose` v1 binary is deprecated; `docker-compose.yml` follows the Compose Specification (no obsolete top-level `version:` key).

Access the dashboard at **http://localhost:8501**.

To stop:

```bash
docker compose down
```

---

### Option 2: Local Setup

1. **Setup Environment**
```bash
# Clone repository
git clone https://github.com/<your-username>/edge-eeg-vigilance-fhir.git
cd edge-eeg-vigilance-fhir

# Create virtual environment (PowerShell)
python -m venv venv
.\venv\Scripts\Activate.ps1
# Linux/macOS: source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Optional (recommended): set a secret key for HMAC-SHA256 pseudonymisation
# PowerShell: $env:BRAINPAUSE_PSEUDONYM_KEY = "your-secret-key"
# Linux/macOS: export BRAINPAUSE_PSEUDONYM_KEY="your-secret-key"
```

2. **Start MQTT Broker**
```bash
docker run -d --name mosquitto -p 1883:1883 -p 9001:9001 \
  -v "$PWD/mosquitto/mosquitto.conf:/mosquitto/config/mosquitto.conf" eclipse-mosquitto:2.0
# Mosquitto 2.0 without a config file only listens on loopback inside the container.
# Without Docker: `amqtt` (included in requirements.txt) also works as a local broker.
```

3. **Run Gateway Pipeline**

Choose one of the operating modes:

```bash
# Default: held-out COG-BCI session replay (out-of-sample, REPLAY banner)
python src/gateway_main.py --config config/config.yaml

# Decision-layer demo: scripted simulated probabilities to demonstrate alerts (SIMULATED banner)
python src/gateway_main.py --config config/demo_decision_layer.yaml

# Synthetic 512 Hz ThinkGear stream (tests parser + raw quality; no pause model)
python src/gateway_main.py --source synthetic

# BrainLink app CSV/XLSX replay
python src/gateway_main.py --source replay --input-file path/to/brainlink_export.csv

# Live headband via serial / Bluetooth SPP (if no packets arrive, retry with --baud 115200)
python src/gateway_main.py --source serial --port <port> --baud 57600
```

4. **Run Dashboard (separate terminal)**
```bash
streamlit run dashboard/app_streamlit.py
```
Open **http://localhost:8501** in your browser.

5. **Optional: Export MQTT Observations to CSV (separate terminal)**
```bash
python mqtt_subscriber.py --host localhost --output data/mqtt_observations.csv --duration 30
```

---

## Running Tests

Run the full automated suite (**209 tests**):

```bash
python -m pytest -q
# Or verbose:
pytest tests/ -v
```

Coverage includes acquisition & ThinkGear binary parser/sources, raw-signal quality validation, quality gate, decision layer, FHIR R4/R4B schema & committed example drift checks, SQLite local store migrations/erasure/retention, LGPD pseudonymisation, model evaluation, label integrity, PVT task logic, demo configuration guards, dashboard view-model, and end-to-end MQTT integration (`tests/test_mqtt_integration.py` starts an in-process `amqtt` broker so no Mosquitto instance is required).

---

## Tools & Analysis Scripts

- **Label Integrity Guard (`tools/check_labels.py`):**
  - `python tools/check_labels.py data/cog_bci_pvt_features.csv` — fails (exit 1) if different sessions share the same reaction-time sequence (currently fails on the committed CSV; see `docs/label_audit.md`).
  - `python tools/check_labels.py --raw-root <COG-BCI-dir> --pattern "sub-*/ses-*/behavioral/PVT.mat"` — SHA-256 duplicate check on raw behavioural archives.
- **Psychomotor Vigilance Task (`tools/pvt.py`):**
  - 10-minute PVT + sync markers + eyes-open/eyes-closed rest blocks (stdlib only) logged on the same monotonic clock as EEG capture; protocol in `protocol/pvt_protocol.md`.
  - Dry run: `python tools/pvt.py --simulate --duration-s 120 --out-dir /tmp/pvt_dry`.
- **Model Evaluation Pipeline (`analysis/evaluate_model.py`):**
  - `python -m analysis.evaluate_model --stage audit|cv|heldout|permutation` (or no `--stage` to run all stages) — reproduces all tables and artifacts in `analysis/results/` and `docs/predictive-model-report.md`.
- **Raw Quality Filter Validation (`src/raw_quality.py`):**
  - `python -m src.raw_quality --validate --n 300 --seed 1` — benchmarks sensitivity/specificity against synthetic artifacts (`docs/quality_filter_validation.md`).
- **FHIR Example & CodeSystem Generator (`fhir/generate_examples.py`):**
  - `python fhir/generate_examples.py` — regenerates `fhir/CodeSystem-brainpause.json` and the synthetic FHIR R4/R4B examples in `fhir/examples/`.
- **MQTT Observation Exporter (`mqtt_subscriber.py`):**
  - `python mqtt_subscriber.py --host localhost --output data/mqtt_observations.csv` — subscribes to FHIR observations and writes flat CSV summaries.

---

## Repository Structure & Documentation

| Path | Purpose |
|---|---|
| `src/` | Core edge pipeline (`gateway_main.py`, `simulator.py`, `quality_gate.py`, `raw_quality.py`, `predictor.py`, `decision_layer.py`, `fhir_builder.py`, `local_store.py`, `mqtt_client.py`, `privacy.py`, `config_loader.py`) |
| `src/thinkgear/` | NeuroSky ThinkGear serial stream parser, config, synthetic 512 Hz generator, and live/replay sources |
| `dashboard/` | Streamlit UI (`app_streamlit.py`) and pure testable presentation helpers (`view_model.py`) |
| `config/` | Runtime configuration (`config.yaml`) and simulated decision-layer demo profile (`demo_decision_layer.yaml`) |
| `fhir/` | Provisional FHIR `CodeSystem-brainpause.json`, generator script, and schema-validated example resources (`examples/`) |
| `analysis/` | Reproducible participant-wise evaluation (`evaluate_model.py`) and saved JSON/CSV results (`results/`) |
| `tools/` | Label integrity checker (`check_labels.py`) and Psychomotor Vigilance Task runner (`pvt.py`) |
| `protocol/` | Operational n-of-1 PVT collection and synchronisation protocol (`pvt_protocol.md`) |
| `models/` | Held-out demo model (`vigilance_model_heldout.joblib`) and legacy comparison artifact (`vigilance_model.joblib`) |
| `data/` | Feature datasets (`cog_bci_pvt_features.csv`, `demo_replay_heldout.csv`, `synthetic_eeg.csv`), training notebooks, and local SQLite store |
| `tests/` | 209 unit and integration tests |
| `docs/` | Technical & governance reports: `acquisition_sources.md`, `predictive-model-report.md`, `label_audit.md`, `quality_filter_validation.md`, `lgpd_compliance.md`, `ai_use_statement.md` |

---

## Configuration

Edit `config/config.yaml` (or use `config/demo_decision_layer.yaml` for the simulated alert demo) to adjust pipeline parameters:

| Section | Parameter | Default | Purpose |
|---|---|---|---|
| `mqtt` | `broker_host` | `localhost` | MQTT broker address (overridden by `MQTT_BROKER_HOST` in Docker) |
| `mqtt` | `broker_port` | `1883` | MQTT TCP listening port |
| `mqtt` | `topic_template` | `study/{user_id}/eeg/observation` | Publish topic pattern |
| `source` | `type` | `csv_features` | Acquisition source: `csv_features`, `replay`, `synthetic`, `serial` |
| `simulator` | `input_file` | `data/demo_replay_heldout.csv` | Replay CSV (`null` enables synthetic generator) |
| `inference` | `enabled` | `true` | Enables local model scoring (`false` in `demo_decision_layer.yaml`) |
| `inference` | `model_path` | `models/vigilance_model_heldout.joblib` | Path to trained joblib artifact |
| `decision` | `persistence_n_seconds` | `30` | Sustained drop duration (signal time) before pause suggestion |
| `decision` | `probability_threshold` | `0.581` | Cutoff for vigilance-drop state (held-out nested threshold) |
| `decision` | `window_step_seconds` | `8.0` | Time span of one window (COG-BCI replay only; live sources infer it) |
| `decision` | `refractory_minutes` | `20` | Cooldown period after a pause suggestion |
| `decision` | `max_alerts_per_hour` | `2` | Hourly pause suggestion ceiling |
| `quality` | `unmeasured_policy` | `pass_unverified` | Handling when quality is not measured: `pass_unverified` or `reject` |
| `quality` | `contact_quality_max_threshold` | `50.0` | Max contact error (0 = best) |
| `quality` | `imu_motion_max_threshold` | `1.5` | Max allowable head movement |
| `quality` | `blink_count_max_threshold` | `3` | Max blinks per 2 s window |
| `quality` | `emg_power_max_threshold` | `30.0` | Max EMG / high-beta proxy power |
| `quality.raw` | `clip_frac_max`, `emg_rel_max`, `blink_rate_max_per_min` | `0.01`, `0.30`, `30.0` | Raw 512 Hz Fp1 artifact detector thresholds (`src/raw_quality.py`) |
| `privacy` | `enforce_pseudonymization` | `true` | Pseudonymise direct identifiers before ingestion |
| `privacy` | `retention_days` | `7` | Days to retain published records in SQLite before purge |
| `privacy` | `legal_basis` | `LGPD Art. 11, I (...)` | Declared LGPD legal basis metadata |

Environment variables:
- `MQTT_BROKER_HOST`: overrides `mqtt.broker_host` (used in `docker-compose.yml`).
- `BRAINPAUSE_PSEUDONYM_KEY`: secret key enabling HMAC-SHA256 pseudonymisation in `src/privacy.py`.

---

## Production Recommendations

1. **Secure MQTT (MQTTS):** Enable TLS 1.3 with AES-256 and mutual client authentication (mTLS) on port 8883; never use a public unencrypted broker for non-synthetic data.
2. **At-Rest Encryption:** Use SQLCipher or OS-level volume encryption (BitLocker / LUKS) for `data/fhir_observations.db`.
3. **Keyed Pseudonymisation:** Set `BRAINPAUSE_PSEUDONYM_KEY` via secret management (never commit the key) and store any name↔ID table outside the repository.
4. **Provisional FHIR CodeSystem URL:** Replace `https://brainpause.example.org/fhir/CodeSystem/brainpause` with a project-controlled canonical URL.
5. **Informed Consent & Governance:** Obtain specific, highlighted written consent from each volunteer (LGPD Art. 11, I, plus international transfer consent under Art. 33, VIII where applicable); see `docs/lgpd_compliance.md`.
6. **AI Use Disclosure:** Tools, scope, and verification steps are declared in `docs/ai_use_statement.md`.

---

## License & Attribution

Developed for the **Master's Programme in Applied Computing at UNISINOS (2026)**. Licensed for academic and research purposes.
