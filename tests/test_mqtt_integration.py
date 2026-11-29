"""End-to-end MQTT chain: gateway publisher -> broker -> mqtt_subscriber (and dashboard parser).

Runs an in-process ``amqtt`` broker on a free localhost port, so no
Mosquitto installation is needed.  The test is skipped (not failed) when
``amqtt`` is missing or no local TCP port can be bound.
"""

import asyncio
import csv
import json
import socket
import threading
import time
from datetime import datetime, timezone

import pytest

amqtt_broker = pytest.importorskip("amqtt.broker")
paho = pytest.importorskip("paho.mqtt.client")

import mqtt_subscriber  # noqa: E402
from dashboard.view_model import parse_fhir_observation  # noqa: E402
from src.config_loader import DecisionConfig, QualityConfig, MqttConfig  # noqa: E402
from src.decision_layer import AlertDecisionEngine  # noqa: E402
from src.fhir_builder import build_fhir_observation, observation_to_json  # noqa: E402
from src.mqtt_client import MqttPublisher  # noqa: E402
from src.quality_gate import QualityGate  # noqa: E402


def _free_port() -> int:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            return s.getsockname()[1]
    except OSError as exc:  # sandbox without loopback networking
        pytest.skip(f"cannot bind a local TCP port: {exc}")


def _wait_port(port: int, timeout_s: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                return True
        except OSError:
            time.sleep(0.05)
    return False


@pytest.fixture
def broker_port():
    port = _free_port()
    config = {
        "listeners": {"default": {"type": "tcp", "bind": f"127.0.0.1:{port}"}},
        "plugins": {"amqtt.plugins.authentication.AnonymousAuthPlugin": {"allow_anonymous": True}},
    }
    loop = asyncio.new_event_loop()
    started = threading.Event()
    holder = {}

    def _run():
        asyncio.set_event_loop(loop)
        broker = amqtt_broker.Broker(config, loop=loop)
        holder["broker"] = broker
        try:
            loop.run_until_complete(broker.start())
        except Exception as exc:  # pragma: no cover - environment dependent
            holder["error"] = exc
        started.set()
        loop.run_forever()

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()
    started.wait(10)
    if "error" in holder or not _wait_port(port):
        loop.call_soon_threadsafe(loop.stop)
        pytest.skip(f"amqtt broker did not start: {holder.get('error')}")
    yield port
    fut = asyncio.run_coroutine_threadsafe(holder["broker"].shutdown(), loop)
    try:
        fut.result(timeout=10)
    finally:
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=5)


def _observation_json(user_id: str, window_id: int) -> str:
    window = {
        "timestamp": datetime(2026, 11, 30, 21, 0, window_id, tzinfo=timezone.utc).isoformat(),
        "user_id": user_id,
        "device_id": "tgam-headband-01",
        "window_id": window_id,
        "raw_alpha": 9.0,
        "raw_theta": 12.0,
        "alpha_theta_ratio": 0.75,
        "contact_quality": 0.0,
        "imu_motion": 0.1,
        "p_vigilance_drop": 0.81,
        "blink_count": 0,
        "emg_power": 10.0,
    }
    quality = QualityGate(QualityConfig()).evaluate_window(window)
    decision = AlertDecisionEngine(DecisionConfig()).process_window(
        0.81, quality.is_usable, datetime.fromisoformat(window["timestamp"])
    )
    obs = build_fhir_observation(
        window=window, quality_eval=quality, decision_result=decision,
        user_id=user_id, device_id="tgam-headband-01",
    )
    return observation_to_json(obs)


def test_gateway_publish_reaches_subscriber_csv(broker_port, tmp_path):
    user_id = "user-01"
    topic = MqttConfig().topic_template.format(user_id=user_id)
    out_csv = tmp_path / "mqtt_observations.csv"

    # --- Subscriber: the repo's mqtt_subscriber callbacks + CSV exporter ---
    exporter = mqtt_subscriber.CsvObservationExporter(str(out_csv))
    received = []
    subscribed = threading.Event()
    sub = paho.Client(callback_api_version=paho.CallbackAPIVersion.VERSION2, client_id="it-sub")
    sub.user_data_set({"topic": "study/+/eeg/observation", "exporter": exporter})

    def _on_connect(client, userdata, flags, rc, properties=None):
        mqtt_subscriber.on_connect(client, userdata, flags, rc, properties)

    def _on_subscribe(client, userdata, mid, reason_codes, properties=None):
        subscribed.set()

    def _on_message(client, userdata, message):
        mqtt_subscriber.on_message(client, userdata, message)
        received.append(message.payload.decode("utf-8"))

    sub.on_connect = _on_connect
    sub.on_subscribe = _on_subscribe
    sub.on_message = _on_message
    sub.connect("127.0.0.1", broker_port, 30)
    sub.loop_start()
    assert subscribed.wait(10), "subscriber did not get SUBACK"

    # --- Publisher: the gateway's MqttPublisher ---
    pub = MqttPublisher(broker_host="127.0.0.1", broker_port=broker_port, client_id="it-gateway")
    try:
        assert pub.connect(retry_count=3, retry_delay=0.2) is True
        payloads = [_observation_json(user_id, i) for i in range(3)]
        for p in payloads:
            assert pub.publish(topic, p, qos=1) is True

        deadline = time.monotonic() + 10
        while len(received) < 3 and time.monotonic() < deadline:
            time.sleep(0.05)
    finally:
        pub.disconnect()
        sub.loop_stop()
        sub.disconnect()
        exporter.close()

    assert received == payloads  # same bytes, same order (single publisher, QoS 1)

    with out_csv.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert [r["observation_id"] for r in rows] == [f"obs-{user_id}-w{i}" for i in range(3)]
    assert all(r["topic"] == topic for r in rows)
    assert all(r["subject_id"] == user_id for r in rows)
    assert float(rows[0]["p_vigilance_drop"]) == pytest.approx(0.81)
    assert rows[0]["quality_gate_status"] == "usable"

    # The dashboard parser accepts what came over the wire.
    parsed = parse_fhir_observation(received[0])
    assert parsed["is_usable"] is True
    assert parsed["vigilance_state"] == "Lower vigilance"
    assert json.loads(received[0])["resourceType"] == "Observation"
