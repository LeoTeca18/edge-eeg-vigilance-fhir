"""Main Edge Orchestrator Pipeline — coordinates all four architecture layers.

WHY THIS MODULE EXISTS
----------------------
The individual modules (simulator, quality gate, decision engine, FHIR
builder, local SQLite store, MQTT publisher) are each responsible for a
single concern. This module is the central orchestrator that wires them
together into a robust, real-time, offline-first processing pipeline.

KEY ARCHITECTURAL RESPONSIBILITIES
----------------------------------
    1. **Offline-First Resilience**: Persists every FHIR Observation to a local
       SQLite database before attempting network transport. If the MQTT broker
       is unreachable, edge inference continues uninterrupted.
    2. **Session FHIR Device Lifecycle**: Instantiates and persists the formal
       FHIR R4 Device resource on session startup so that downstream observation
       references (Observation.device) are anchored to a registered hardware entity.
    3. **Live Demo Orchestration**: Exposes comprehensive CLI controls to run
       continuous demonstrations, switch between synthetic generation and dataset
       file replay, configure playback cadence, and enable cyclic looping.
    4. **Zero-Cloud Raw EEG**: Processes signals strictly at the edge; raw EEG
       time-series are never streamed to remote networks.
"""

import argparse
import logging
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

# Ensure project root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config_loader import load_config
from src.decision_layer import AlertDecisionEngine
from src.fhir_builder import build_fhir_device, build_fhir_observation, observation_to_json
from src.local_store import LocalFhirStore
from src.mqtt_client import MqttPublisher
from src.privacy import pseudonymize_identifier
from src.acquisition_base import AcquisitionSource
from src.predictor import EXPECTED_FEATURES, VigilancePredictor
from src.quality_gate import audit_quality_columns, unmeasured_from_audit, QualityGate, QualityGateResult
from src.simulator import StreamSimulator
from src.thinkgear.config import SourceConfig, load_source_config
from src.thinkgear.sources import ThinkGearSource, build_thinkgear_source

# Configure structured logging with human-readable timestamps.
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    datefmt="%H:%M:%S",
    stream=sys.stdout,
)
logger = logging.getLogger("EdgeGateway")

# Window keys read by QualityGate.evaluate_window(); a ThinkGear source sets
# them to None when the measurement does not exist (e.g. no POOR_SIGNAL in an
# app export, no IMU on the headband).
QUALITY_INPUT_KEYS = ("contact_quality", "imu_motion", "blink_count", "emg_power")
MODEL_NOT_APPLICABLE = "model-not-applicable"


def _without_none(window: Dict[str, Any], keys: Iterable[str]) -> Dict[str, Any]:
    """Shallow copy of ``window`` without the given keys whose value is None."""
    return {k: v for k, v in window.items() if not (k in keys and v is None)}


def model_features_missing(window: Dict[str, Any], features: Iterable[str] = EXPECTED_FEATURES) -> List[str]:
    """Model features absent or None in this window (empty list = compatible)."""
    return [name for name in features if window.get(name) is None]


def build_source(
    source_cfg: SourceConfig,
    simulator_kwargs: Dict[str, Any],
    input_file: Optional[str] = None,
    serial_port: Optional[str] = None,
    baudrate: Optional[int] = None,
) -> AcquisitionSource:
    """Instantiates the acquisition source selected by ``source.type``.

    ``csv_features`` (default) keeps the historical StreamSimulator replay of
    the COG-BCI feature CSV (or its synthetic window generator when
    ``simulator.input_file`` is null). The other types are ThinkGear sources.
    """
    if source_cfg.type == "csv_features":
        return StreamSimulator(**simulator_kwargs)
    if source_cfg.type == "replay" and simulator_kwargs.get("loop_playback") is False:
        source_cfg = source_cfg.model_copy(
            update={"replay": source_cfg.replay.model_copy(update={"loop": False})}
        )
    return build_thinkgear_source(
        source_cfg,
        user_id=simulator_kwargs["user_id"],
        device_id=simulator_kwargs["device_id"],
        input_file=input_file,
        port=serial_port,
        baudrate=baudrate,
    )


def run_pipeline(
    config_path: str = "config/config.yaml",
    max_windows: Optional[int] = None,
    input_file: Optional[str] = None,
    loop_playback: Optional[bool] = None,
    stream_interval: Optional[float] = None,
    user_id_override: Optional[str] = None,
    device_id_override: Optional[str] = None,
    source_type: Optional[str] = None,
    serial_port: Optional[str] = None,
    baudrate: Optional[int] = None,
) -> None:
    """Executes the main edge gateway processing loop.

    Args:
        config_path: Filesystem path to the YAML configuration file.
        max_windows: Optional maximum number of windows to process.
        input_file: Optional override for the dataset/CSV replay file.
        loop_playback: Optional override for continuous loop playback.
        stream_interval: Optional override for window emission interval.
        user_id_override: Optional override for subject user ID.
        device_id_override: Optional override for sensor device ID.
        source_type: Optional override for ``source.type`` (csv_features,
            replay, synthetic, serial).
        serial_port: Optional override for ``source.serial.port``.
        baudrate: Optional override for ``source.serial.baudrate``.
    """
    logger.info("Initializing Edge-First EEG Vigilance Architecture...")
    config = load_config(config_path)
    source_cfg = load_source_config(config_path)
    if source_type is not None:
        source_cfg = source_cfg.model_copy(update={"type": source_type})

    # Apply runtime CLI overrides
    effective_input_file = input_file if input_file is not None else config.simulator.input_file
    effective_interval = stream_interval if stream_interval is not None else config.simulator.stream_interval_seconds
    effective_loop = loop_playback if loop_playback is not None else getattr(config.simulator, "loop_playback", True)
    raw_user_id = user_id_override if user_id_override is not None else config.simulator.user_id
    effective_device_id = device_id_override if device_id_override is not None else config.simulator.device_id

    # LGPD Privacy: Ensure subject identifier is pseudonymised (Art. 13)
    if config.privacy.enforce_pseudonymization:
        effective_user_id = pseudonymize_identifier(raw_user_id)
        if effective_user_id != raw_user_id:
            logger.info(f"LGPD Pseudonymisation applied: '{raw_user_id}' -> '{effective_user_id}'")
    else:
        effective_user_id = raw_user_id

    # -------------------------------------------------------------------------
    # Step 1: Instantiate Core Components
    # -------------------------------------------------------------------------
    simulator = build_source(
        source_cfg,
        simulator_kwargs=dict(
            input_file=effective_input_file,
            stream_interval_seconds=effective_interval,
            user_id=effective_user_id,
            device_id=effective_device_id,
            loop_playback=effective_loop,
        ),
        input_file=input_file,
        serial_port=serial_port,
        baudrate=baudrate,
    )

    # Reproducible scripted scenario (legacy synthetic generator uses `random`).
    if getattr(config.simulator, "random_seed", None) is not None:
        random.seed(config.simulator.random_seed)

    # Provenance of every Observation (FHIR meta.tag + method): never claim a
    # live device unless the serial source is in use.
    if source_cfg.type == "serial":
        provenance = "device-live"
    elif source_cfg.type == "synthetic" or (source_cfg.type == "csv_features" and not effective_input_file):
        provenance = "simulated"
    else:
        provenance = "session-replay"

    # Quality fields that the source does not measure (e.g. the COG-BCI CSV has
    # them all at 0; BrainLink app exports carry no POOR_SIGNAL): the gate labels
    # those windows "not measured" instead of passing them silently as "ok".
    unmeasured_quality: set = set()
    source_df = getattr(simulator, "df", None)
    if source_df is not None:
        unmeasured_quality = unmeasured_from_audit(audit_quality_columns(source_df))
        if unmeasured_quality:
            logger.warning(
                "Source does not measure quality fields %s: gate output labelled not_measured",
                sorted(unmeasured_quality),
            )
    quality_gate = QualityGate(config.quality, unmeasured_fields=unmeasured_quality)

    # One CSV row = one 8 s epoch: declare the step for feature replay only;
    # live/ThinkGear sources infer it from timestamps.
    declared_step = (
        config.decision.window_step_seconds
        if source_cfg.type == "csv_features" and effective_input_file
        else None
    )
    decision_engine = AlertDecisionEngine(
        config.decision,
        window_step_seconds=declared_step,
        max_gap_seconds=config.decision.max_gap_seconds,
    )
    predictor = None
    if config.inference.enabled:
        predictor = VigilancePredictor(config.inference.model_path)
        logger.info(f"Loaded local vigilance model from '{predictor.model_path}'")

    mqtt_publisher = MqttPublisher(
        broker_host=config.mqtt.broker_host,
        broker_port=config.mqtt.broker_port,
        client_id=config.mqtt.client_id,
        keepalive=config.mqtt.keepalive,
    )

    # -------------------------------------------------------------------------
    # Step 1b: Initialise Local FHIR Store (Offline-First Persistence)
    # -------------------------------------------------------------------------
    local_store = LocalFhirStore()
    logger.info(f"Local FHIR Store initialised at '{local_store.db_path}'")

    # LGPD Storage Limitation: Purge old published observations on startup (Art. 16)
    if config.privacy.retention_days > 0:
        purged = local_store.purge_old_published_observations(config.privacy.retention_days)
        if purged > 0:
            logger.info(f"LGPD Retention Policy: Cleaned {purged} old published records from edge store.")

    # -------------------------------------------------------------------------
    # Step 1c: Register Session FHIR R4 Device Resource
    # Persists the Device resource locally so that Observation.device references
    # are resolvable. Also publishes to MQTT topic if connected.
    # -------------------------------------------------------------------------
    fhir_device = build_fhir_device(
        device_id=effective_device_id,
        manufacturer="Macrotellect" if source_cfg.type == "serial" else "NeuroSky",
        model_name=(
            "BrainLink (NeuroSky TGAM module)" if source_cfg.type == "serial"
            else "TGAM Single-Channel EEG Headband (no physical device: replay/simulation)"
        ),
        source_type=provenance,
    )
    device_json = fhir_device.model_dump_json(exclude_none=True)
    local_store.save_observation(
        observation_id=f"device-{effective_device_id}",
        subject_id=effective_user_id,
        timestamp=datetime.now(timezone.utc).isoformat(),
        fhir_json=device_json,
        mqtt_published=False,
    )
    logger.info(f"Session FHIR Device resource initialized: '{fhir_device.id}'")

    # -------------------------------------------------------------------------
    # Step 2: Establish MQTT Broker Connection
    # -------------------------------------------------------------------------
    logger.info(f"Connecting to MQTT Broker at {config.mqtt.broker_host}:{config.mqtt.broker_port}...")
    connected = mqtt_publisher.connect(retry_count=2, retry_delay=0.2)
    if not connected:
        logger.warning("Proceeding without active MQTT connection (messages will be persisted locally).")
    else:
        # Publish Device metadata to topic study/<user>/eeg/device
        device_topic = f"study/{effective_user_id}/eeg/device"
        if mqtt_publisher.publish(device_topic, device_json, qos=1):
            local_store.mark_as_published(f"device-{effective_device_id}")

    topic = config.mqtt.topic_template.format(user_id=effective_user_id)
    if source_cfg.type != "csv_features":
        mode_descr = f"ThinkGear source '{source_cfg.type}'"
    elif effective_input_file:
        mode_descr = f"Replay ('{effective_input_file}', loop={effective_loop})"
    else:
        mode_descr = "Synthetic Generator"
    logger.info(f"Pipeline Active ({mode_descr}). Publishing FHIR Observations to '{topic}'")

    # -------------------------------------------------------------------------
    # Step 3: Stream & Process Loop
    # -------------------------------------------------------------------------
    processed_count = 0
    warned_quality_missing: set = set()
    warned_model_missing = False
    try:
        for window in simulator.stream_windows(max_windows=max_windows):
            window_idx = window.get("window_id", processed_count)

            # Step A: Evaluate Signal Quality
            # Inputs that a source reports as None (measurement absent) are
            # not passed to the gate; they are recorded on the window and
            # logged once, so "not measured" is never silently read as 0.
            quality_missing = [k for k in QUALITY_INPUT_KEYS if k in window and window[k] is None]
            if quality_missing:
                window["quality_inputs_missing"] = quality_missing
                new_missing = set(quality_missing) - warned_quality_missing
                if new_missing:
                    warned_quality_missing |= new_missing
                    logger.warning(
                        "Quality inputs not provided by this source (not assessed by the gate): %s",
                        ", ".join(sorted(new_missing)),
                    )
            quality_eval = quality_gate.evaluate_window(_without_none(window, QUALITY_INPUT_KEYS))
            window["signal_quality_status"] = quality_eval.status.value

            # Step A1: Check that the window lives in the model's feature space.
            # ThinkGear windows (single frontal channel, ASIC units) do not carry
            # the COG-BCI multi-channel features: the model is NOT applicable and
            # no probability is fabricated for them.
            if predictor is not None:
                missing_features = model_features_missing(window)
                model_applicable = not missing_features
            else:
                missing_features = []
                model_applicable = window.get("p_vigilance_drop") is not None
            if not model_applicable and not warned_model_missing:
                warned_model_missing = True
                logger.warning(
                    "Vigilance model not applicable to feature space '%s' (missing: %s). "
                    "Windows are recorded as indeterminate; no P(drop) is produced.",
                    window.get("feature_space", "unknown"),
                    ", ".join(missing_features) or "p_vigilance_drop",
                )

            # Step A2: Run model inference only on physically reliable windows.
            # The probability for class 1 (vigilance drop) replaces the
            # simulator/replay placeholder used before a trained model existed.
            if not model_applicable:
                p_drop = 0.0  # engine input only; is_usable=False below
                window["vigilance_state_label"] = MODEL_NOT_APPLICABLE
                quality_eval = quality_eval.model_copy(
                    update={
                        "status": QualityGateResult.INDETERMINATE,
                        "reasons": list(quality_eval.reasons)
                        + [
                            "Vigilance model not applicable to feature space "
                            f"'{window.get('feature_space', 'unknown')}'"
                        ],
                    }
                )
            elif predictor is not None and quality_eval.is_usable:
                prediction = predictor.predict(window)
                p_drop = prediction.p_vigilance_drop
                # Calibration windows carry no probability (the 0.0 returned by
                # the predictor is an engine input only, never reported).
                window["p_vigilance_drop"] = None if prediction.state_label == "calibrating" else p_drop
                window["vigilance_state"] = prediction.state
                window["vigilance_state_label"] = prediction.state_label
            else:
                p_drop = float(window.get("p_vigilance_drop") or 0.0)

            # Step B: Evaluate Stateful Decision Engine
            ts_iso = window.get("timestamp")
            dt_obj = datetime.fromisoformat(ts_iso) if ts_iso else datetime.now(timezone.utc)
            decision_result = decision_engine.process_window(
                p_vigilance_drop=p_drop,
                is_usable=quality_eval.is_usable,
                timestamp=dt_obj,
            )

            # Step C: Build FHIR R4 Observation Resource
            fhir_obs = build_fhir_observation(
                # None-valued numbers are dropped for the builder; it only
                # emits them for usable windows, which always have them.
                window=_without_none(window, ("p_vigilance_drop", "alpha_theta_ratio")),
                quality_eval=quality_eval,
                decision_result=decision_result,
                user_id=effective_user_id,
                device_id=effective_device_id,
                source_type=provenance,
                quality_measured=(
                    getattr(quality_eval, "is_verified", True)
                    and not window.get("quality_inputs_missing")
                ),
            )
            fhir_json = observation_to_json(fhir_obs)

            # Step C2: Write-ahead persistence to local SQLite store
            local_store.save_observation(
                observation_id=fhir_obs.id,
                subject_id=effective_user_id,
                timestamp=window.get("timestamp", ""),
                fhir_json=fhir_json,
                mqtt_published=False,
            )

            # Step D: Publish Payload over MQTT
            pub_status = mqtt_publisher.publish(topic, fhir_json, qos=1)
            if pub_status:
                local_store.mark_as_published(fhir_obs.id)

            # Step E: Diagnostic Telemetry Log
            signal_ok = window.get("signal_quality_status") == QualityGateResult.USABLE.value
            status_label = "[OK]" if signal_ok else "[REJECTED: IND]"
            alert_label = "[ALERT DISPATCHED]" if decision_result.trigger_alert else "[NORMAL]"

            p_drop_display = f"{p_drop:.2f}" if quality_eval.is_usable else "IND"
            if not model_applicable:
                inference_label = "N/A (features)"
            else:
                inference_label = window.get("vigilance_state_label", "simulated") if quality_eval.is_usable else "IND"
            logger.info(
                f"Window #{window_idx:03d} | Signal: {status_label:<15} | "
                f"P(drop): {p_drop_display:<4} | Model: {inference_label:<14} | "
                f"Sustained: {decision_result.sustained_seconds:02d}s | "
                f"State: {alert_label} | MQTT: {pub_status}"
            )

            if not quality_eval.is_usable:
                logger.debug(f"  Quality Gate Failure Reasons: {', '.join(quality_eval.reasons)}")

            if decision_result.trigger_alert:
                logger.warning(f"  --> ALERT DISPATCHED: {decision_result.reason}")

            processed_count += 1

    except KeyboardInterrupt:
        logger.info("Pipeline stopped by user (KeyboardInterrupt).")
    finally:
        mqtt_publisher.disconnect()
        local_store.close()
        if isinstance(simulator, ThinkGearSource):
            logger.info(f"ThinkGear parser stats: {simulator.parser.stats.as_dict()}")
            if simulator.events:
                logger.info(f"Acquisition events: {simulator.events}")
        logger.info(f"Pipeline shutdown complete. Total windows processed: {processed_count}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Edge Gateway EEG Vigilance Orchestrator & Demo Runner")
    parser.add_argument(
        "--config",
        default="config/config.yaml",
        help="Path to YAML configuration file",
    )
    parser.add_argument(
        "--max-windows",
        type=int,
        default=None,
        help="Maximum windows to process before exiting (default: infinite loop)",
    )
    parser.add_argument(
        "--input-file",
        type=str,
        default=None,
        help="Path to EEG dataset or app export file (.csv / .xlsx) for live replay",
    )
    parser.add_argument(
        "--no-loop",
        action="store_true",
        default=False,
        help="Disable continuous loop replay when replaying from file",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=None,
        help="Cadence in seconds between window yields (default: 1.0s)",
    )
    parser.add_argument(
        "--user-id",
        type=str,
        default=None,
        help="Subject identifier override",
    )
    parser.add_argument(
        "--device-id",
        type=str,
        default=None,
        help="Device identifier override",
    )
    parser.add_argument(
        "--source",
        choices=["csv_features", "replay", "synthetic", "serial"],
        default=None,
        help="Acquisition source override (default: source.type in config, else csv_features)",
    )
    parser.add_argument("--port", default=None, help="Serial port for --source serial")
    parser.add_argument("--baud", type=int, default=None, help="Baud rate for --source serial")
    args = parser.parse_args()

    run_pipeline(
        config_path=args.config,
        max_windows=args.max_windows,
        input_file=args.input_file,
        loop_playback=(not args.no_loop),
        stream_interval=args.interval,
        user_id_override=args.user_id,
        device_id_override=args.device_id,
        source_type=args.source,
        serial_port=args.port,
        baudrate=args.baud,
    )
