"""MQTT subscriber for inspecting and exporting EEG FHIR observations.

Usage:
    python mqtt_subscriber.py --host localhost --output data/mqtt_observations.csv

The CSV contains FHIR fields published by the gateway: vigilance-drop
probability, alpha/theta ratio, signal-quality status, and alert state.
Raw EEG band values are not published by the gateway and cannot be recovered
by this MQTT subscriber.
"""

import argparse
import csv
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import paho.mqtt.client as mqtt


CSV_COLUMNS = (
    "received_at",
    "topic",
    "observation_id",
    "subject_id",
    "timestamp",
    "p_vigilance_drop",
    "alpha_theta_ratio",
    "quality_gate_status",
    "alert_triggered",
)


def _component_value(component: Dict[str, Any]) -> Any:
    """Returns the value carried by one FHIR Observation component."""
    if "valueQuantity" in component:
        return component["valueQuantity"].get("value")
    if "valueBoolean" in component:
        return component["valueBoolean"]
    if "valueCodeableConcept" in component:
        concept = component["valueCodeableConcept"]
        return concept.get("text") or concept.get("coding", [{}])[0].get("code")
    return ""


def fhir_observation_to_row(payload: Dict[str, Any], topic: str) -> Dict[str, Any]:
    """Extracts the published prediction fields from an EEG FHIR Observation."""
    component_values: Dict[str, Any] = {}
    for component in payload.get("component", []):
        codings = component.get("code", {}).get("coding", [])
        if codings and (code := codings[0].get("code")):
            component_values[code] = _component_value(component)

    subject_reference = payload.get("subject", {}).get("reference", "")
    return {
        "received_at": datetime.now(timezone.utc).isoformat(),
        "topic": topic,
        "observation_id": payload.get("id", ""),
        "subject_id": subject_reference.removeprefix("Patient/"),
        "timestamp": payload.get("effectiveDateTime", ""),
        "p_vigilance_drop": component_values.get("p-vigilance-drop", ""),
        "alpha_theta_ratio": component_values.get("alpha-theta-ratio", ""),
        "quality_gate_status": component_values.get("quality-gate-status", ""),
        "alert_triggered": component_values.get("alert-triggered", ""),
    }


class CsvObservationExporter:
    """Appends received FHIR Observation summaries to a CSV file."""

    def __init__(self, output_path: str):
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        write_header = not path.exists() or path.stat().st_size == 0
        self.file = path.open("a", newline="", encoding="utf-8")
        self.writer = csv.DictWriter(self.file, fieldnames=CSV_COLUMNS)
        if write_header:
            self.writer.writeheader()
            self.file.flush()

    def write(self, payload: Dict[str, Any], topic: str) -> None:
        self.writer.writerow(fhir_observation_to_row(payload, topic))
        self.file.flush()

    def close(self) -> None:
        self.file.close()


def on_connect(client, userdata, flags, reason_code, properties=None):
    """Subscribes to the configured observation topic after connecting."""
    del flags, properties
    rc_value = getattr(reason_code, "value", reason_code)
    print(f"Connected rc={rc_value}")
    client.subscribe(userdata["topic"])


def on_message(client, userdata, message):
    """Prints each FHIR message and appends its exportable fields to CSV."""
    del client
    payload_preview = message.payload[:120].decode("utf-8", errors="replace")
    print(f"MSG on {message.topic}: {payload_preview}")
    try:
        payload = json.loads(message.payload.decode("utf-8"))
        userdata["exporter"].write(payload, message.topic)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        print(f"Ignoring non-JSON MQTT payload: {error}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export received EEG FHIR observations to CSV.")
    parser.add_argument("--host", default="mosquitto", help="MQTT broker host; use localhost outside Docker.")
    parser.add_argument("--port", type=int, default=1883, help="MQTT broker port.")
    parser.add_argument("--topic", default="study/+/eeg/observation", help="MQTT topic filter to subscribe to.")
    parser.add_argument("--output", default="data/mqtt_observations.csv", help="CSV file to create or append to.")
    parser.add_argument("--duration", type=float, default=5.0, help="Seconds to listen before exiting.")
    args = parser.parse_args()

    try:
        mqtt_client = mqtt.Client(callback_api_version=mqtt.CallbackAPIVersion.VERSION2, client_id="test-sub")
    except (AttributeError, ValueError):
        mqtt_client = mqtt.Client(client_id="test-sub")

    exporter = CsvObservationExporter(args.output)
    mqtt_client.user_data_set({"topic": args.topic, "exporter": exporter})
    mqtt_client.on_connect = on_connect
    mqtt_client.on_message = on_message
    mqtt_client.connect(args.host, args.port, 60)
    mqtt_client.loop_start()

    try:
        time.sleep(args.duration)
    finally:
        mqtt_client.loop_stop()
        mqtt_client.disconnect()
        exporter.close()
        print(f"Done. CSV saved to {args.output}")
