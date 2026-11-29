# Edge-First EEG Vigilance Architecture

> **Vigilance-Drop Detection via Single-Channel Consumer EEG, Edge Inference, and HL7 FHIR R4 Interoperability** — research question of the seminar; the pipeline is the result, the vigilance model is **not validated** (see *AI (Edge Inference) Component*). Wellness research prototype, not a medical device.
> *Academic Context:* Master's in Applied Computing — UNISINOS (Applied Computing in Healthcare).

---

## Overview

This repository provides an end‑to‑end edge‑computing pipeline that processes, in real time, the frontal signal of a single‑channel consumer EEG device (e.g., NeuroSky TGAM). The system samples telemetry at 1 Hz, evaluates signal quality, mitigates alarm fatigue through stateful decision rules, serialises events as standardized **HL7 FHIR R4 Observations**, and streams them via **MQTT** to an interactive **Streamlit** dashboard.

```text
┌────────────────────────────────────────────────────────┐
│ 1. ACQUISITION   Synthetic Generator / CSV Replay   │
├────────────────────────────────────────────────────────┤
│ 2. EDGE GATEWAY  Quality Gate + Alert Decision Engine│
├────────────────────────────────────────────────────────┤
│ 3. INTEROPERABILITY  FHIR R4 Observations + MQTT Broker │
├────────────────────────────────────────────────────────┤
│ 4. PRESENTATION  Streamlit Live Dashboard & Plotly   │
└────────────────────────────────────────────────────────┘
```

---

## Key Features

- **Edge‑First Processing:** Sub‑second local decision making with no mandatory cloud dependency.
- **Alarm‑Fatigue Mitigation:** Three‑tier alert suppression (persistence, refractory period, rate‑limit).
- **No Data Loss:** Windows rejected due to noise or poor contact are persisted as FHIR Observations: quality component `indeterminate` (interpretation `IND`), numeric components with `dataAbsentReason: error`; when the source does not measure quality at all (COG-BCI replay, BrainLink app export) the quality component carries `dataAbsentReason: not-performed` instead of a silent "ok".
- **Declared provenance:** every Observation states whether it came from a live device, a replay of a recorded session or a simulated signal (`meta.tag` and `Observation.method`); the dashboard shows it in a fixed band.
- **HL7 FHIR R4 Standard:** Interoperable with modern EHR systems (Observation and Device resources).
- **Live Visualization:** Real‑time metrics, alert banners, and timeline charts in Streamlit.

---

## Architecture

The architecture consists of four logical layers (see diagram above):

1. **Acquisition Layer** – selected by `source.type` in `config/config.yaml`: `csv_features` (default: replay of the COG-BCI feature CSV), `replay` (BrainLink app export re-encoded as valid ThinkGear packets), `synthetic` (512 Hz raw signal with labelled artefacts) or `serial` (live headband via the project's own ThinkGear parser, `src/thinkgear/`). See `docs/acquisition_sources.md`.
2. **Edge Gateway** – runs on a lightweight device (Raspberry Pi, Windows laptop, etc.). It performs quality‑gate filtering, runs the AI inference model, and applies the decision engine.
3. **Interoperability Layer** – builds FHIR R4 Observation resources and publishes them to an MQTT broker.
4. **Presentation Layer** – a Streamlit web app consumes the MQTT stream and renders charts, alerts, and raw telemetry.

### AI (Edge Inference) Component

- The inference model is a scikit-learn Random Forest (`models/vigilance_model.joblib`) trained on 22 spectral features from the COG-BCI PVT recordings (Hinss et al., 2023, CC BY 4.0), with per-session z-score calibration on the first 10 windows.
- **Status: model not validated.** The audit of 28/11/2026 found that the behavioural label is the same reaction-time sequence copied across all 84 sessions, that two participants (sub-17, sub-27) are near-duplicates, and that epochs were anchored on the trial-start trigger instead of the stimulus. Participant-wise results and the baselines are in `docs/predictive-model-report.md` and `analysis/`; the label audit and the re-extraction procedure are in `docs/label_audit.md`.
- The model does not apply to ThinkGear windows (single frontal channel, ASIC units); those windows are recorded without a probability and the dashboard shows "signal received (no pause model)".
- The model runs entirely on the edge gateway, ensuring privacy and sub‑second latency.
- Output `P(drop)` is fed to the **Decision Layer** which implements persistence, refractory, and rate‑limit logic.

### IoT Integration

- **MQTT** is the lingua‑franca for device‑to‑cloud communication. The gateway publishes to a topic template `study/{user_id}/eeg/observation`.
- The broker can be a local Mosquitto container (Docker) or a hosted service. Secure MQTT (TLS 1.3 + mTLS) is recommended for production.
- The Streamlit dashboard subscribes to the same broker and updates in real time.

---

## Quickstart

### Option 1: Docker Compose (Recommended)

```bash
docker-compose up --build
```

Access the dashboard at **http://localhost:8501**.

To stop:

```bash
docker-compose down
```

---

### Option 2: Local Setup

1. **Setup Environment**
```bash
# Clone repository
git clone https://github.com/<your‑username>/edge-eeg-vigilance-fhir.git
cd edge-eeg-vigilance-fhir

# Create virtual environment (PowerShell)
python -m venv venv
.\\venv\\Scripts\\Activate.ps1

# Install dependencies
pip install -r requirements.txt
```
2. **Start MQTT Broker**
```bash
docker run -d --name mosquitto -p 1883:1883 -p 9001:9001 \
  -v "$PWD/mosquitto/mosquitto.conf:/mosquitto/config/mosquitto.conf" eclipse-mosquitto:2.0
# Mosquitto 2.0 without a config file only listens on loopback inside the container.
# Without Docker: `amqtt` (pip install amqtt) also works as a local broker.
```
3. **Run Gateway Pipeline**
```bash
python src/gateway_main.py --config config/config.yaml
# Live headband (Monday): python src/gateway_main.py --source serial --port <port> --baud 57600
# (if no packets arrive, retry with --baud 115200)
```
4. **Run Dashboard (separate terminal)**
```bash
streamlit run dashboard/app_streamlit.py
```
Open **http://localhost:8501** in your browser.

---

## Running Tests

```bash
pytest tests/ -v
```
`tests/test_mqtt_integration.py` starts an in-process `amqtt` broker (no Mosquitto needed) and checks gateway → broker → subscriber → dashboard parsing.

## Tools

- `tools/check_labels.py data/cog_bci_pvt_features.csv` — fails if different sessions share the same reaction-time sequence (it fails on the current CSV; see `docs/label_audit.md`).
- `tools/pvt.py` — 10-min Psychomotor Vigilance Task (stdlib only) that logs events on the same monotonic clock as the acquisition; protocol in `protocol/pvt_protocol.md`.
- `python -m src.raw_quality --validate` — artefact-detector validation against synthetic artefacts (`docs/quality_filter_validation.md`).
- `python fhir/generate_examples.py` — regenerates the FHIR R4 examples in `fhir/examples/`.

---

## Configuration

Edit `config/config.yaml` to adjust thresholds, broker settings, and decision‑engine parameters:

| Section | Parameter | Default | Purpose |
|---|---|---|---|
| `mqtt` | `broker_host` | `localhost` | MQTT broker address |
| `mqtt` | `topic_template` | `study/{user_id}/eeg/observation` | Publish topic |
| `decision` | `persistence_n_seconds` | `30` | Sustained drop time before alert |
| `decision` | `probability_threshold` | `0.581` | Cut‑off for vigilance‑drop state |
| `decision` | `window_step_seconds` | `8.0` | Time span of one window (COG-BCI replay only; live sources infer it) |
| `source` | `type` | `csv_features` | Acquisition source: `csv_features`, `replay`, `synthetic`, `serial` |
| `quality` | `unmeasured_policy` | `pass_unverified` | Windows whose quality was not measured: label unverified or reject |
| `decision` | `refractory_minutes` | `20` | Cool‑down period after an alert |
| `decision` | `max_alerts_per_hour` | `2` | Hourly alert ceiling |
| `quality` | `contact_quality_max_threshold` | `50.0` | Max contact error (0 = best) |
| `quality` | `imu_motion_max_threshold` | `1.5` | Max allowable head movement |

---

## Production Recommendations

1. **Secure MQTT (MQTTS):** Enable TLS 1.3 with AES‑256 and mutual certificates on port 8883.
2. **At‑Rest Encryption:** Use SQLCipher or OS‑level volume encryption (BitLocker) for `fhir_observations.db`.
3. **Informed Consent:** Specific, highlighted written consent of each volunteer (LGPD Art. 11, I); see `docs/lgpd_compliance.md`.
4. **AI use:** tools and scope declared in `docs/ai_use_statement.md`.

---

## License & Attribution

Developed for the **Master's Programme in Applied Computing at UNISINOS (2026)**. Licensed for academic and research purposes.
