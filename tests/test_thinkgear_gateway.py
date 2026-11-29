"""Gateway integration with the acquisition sources (src/gateway_main.py)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

import src.gateway_main as gateway
from src.simulator import StreamSimulator
from src.thinkgear.config import SourceConfig
from src.thinkgear.parser import ASIC_BAND_NAMES
from src.thinkgear.sources import ExportReplaySource, SyntheticThinkGearSource

REPO_ROOT = Path(__file__).resolve().parent.parent


class _FakeStore:
    instances = []

    def __init__(self, *args, **kwargs):
        self.rows = []
        self.db_path = ":memory:"
        _FakeStore.instances.append(self)

    def purge_old_published_observations(self, days):
        return 0

    def save_observation(self, observation_id, subject_id, timestamp, fhir_json, mqtt_published):
        self.rows.append(json.loads(fhir_json))

    def mark_as_published(self, observation_id):
        pass

    def close(self):
        pass


class _FakePublisher:
    def __init__(self, **kwargs):
        pass

    def connect(self, **kwargs):
        return False

    def publish(self, *args, **kwargs):
        return False

    def disconnect(self):
        pass


@pytest.fixture
def pipeline(tmp_path, monkeypatch):
    monkeypatch.chdir(REPO_ROOT)
    monkeypatch.setattr(gateway, "LocalFhirStore", _FakeStore)
    monkeypatch.setattr(gateway, "MqttPublisher", _FakePublisher)
    _FakeStore.instances.clear()
    config = yaml.safe_load((REPO_ROOT / "config" / "config.yaml").read_text())
    config["simulator"]["stream_interval_seconds"] = 0
    config["source"]["synthetic"]["speed"] = 0
    config["source"]["replay"]["speed"] = 0
    config_path = tmp_path / "config.yaml"

    def run(source_overrides=None, simulator_overrides=None, **kwargs):
        cfg = json.loads(json.dumps(config))
        cfg["source"].update(source_overrides or {})
        cfg["simulator"].update(simulator_overrides or {})
        config_path.write_text(yaml.safe_dump(cfg))
        gateway.run_pipeline(config_path=str(config_path), **kwargs)
        return [r for r in _FakeStore.instances[-1].rows if r.get("resourceType") == "Observation"]

    return run


def _component(observation, code):
    for comp in observation["component"]:
        if comp["code"]["coding"][0]["code"] == code:
            return comp
    raise KeyError(code)


def test_build_source_default_is_csv_feature_replay():
    kwargs = dict(input_file=None, stream_interval_seconds=0, user_id="u", device_id="d", loop_playback=False)
    assert isinstance(gateway.build_source(SourceConfig(), kwargs), StreamSimulator)
    assert isinstance(gateway.build_source(SourceConfig(type="synthetic"), kwargs), SyntheticThinkGearSource)


def test_default_csv_features_mode_still_runs_model(pipeline):
    observations = pipeline(max_windows=12)
    assert len(observations) == 12
    # The model still runs on the replay (windows after the 10-window calibration
    # carry a probability) ...
    scored = [o for o in observations if "valueQuantity" in _component(o, "p-vigilance-drop")]
    assert scored, "COG-BCI replay must keep producing model outputs"
    # ... but the CSV does not measure signal quality (all quality fields are 0),
    # so no window may claim a measured "usable" quality, and provenance is replay.
    for obs in observations:
        quality = _component(obs, "quality-gate-status")
        assert quality.get("valueCodeableConcept", {}).get("text") != "usable"
        assert any(t.get("code") == "session-replay" for t in obs["meta"]["tag"])


def test_synthetic_source_runs_and_marks_model_not_applicable(pipeline):
    observations = pipeline(max_windows=5, source_type="synthetic")
    assert len(observations) == 5
    for obs in observations:
        p_drop = _component(obs, "p-vigilance-drop")
        assert "valueQuantity" not in p_drop and "dataAbsentReason" in p_drop


def test_replay_source_runs_with_absent_poor_signal(pipeline, tmp_path):
    rng = np.random.default_rng(1)
    df = pd.DataFrame({name.replace("_", " ").title(): rng.integers(1_000, 100_000, 4) for name in ASIC_BAND_NAMES})
    df = df.rename(columns={"Mid Gamma": "Middle Gamma"})
    df["Attention"] = [40, 50, 60, 70]
    export = tmp_path / "export.csv"
    df.to_csv(export, index=False)
    observations = pipeline(max_windows=4, source_type="replay", input_file=str(export))
    assert len(observations) == 4


def test_legacy_synthetic_simulator_no_longer_crashes_with_model_enabled(pipeline):
    # Before this change: ValueError "missing required model feature: raw_delta".
    observations = pipeline(max_windows=3, simulator_overrides={"input_file": None})
    assert len(observations) == 3


def test_quality_gate_sees_none_as_not_measured_not_as_zero():
    window = {"contact_quality": None, "imu_motion": 0.2, "blink_count": None, "emg_power": None, "x": None}
    view = gateway._without_none(window, gateway.QUALITY_INPUT_KEYS)
    assert view == {"imu_motion": 0.2, "x": None}
    assert window["contact_quality"] is None  # original untouched


def test_model_features_missing_lists_none_and_absent():
    assert gateway.model_features_missing({"a": 1, "b": None}, ("a", "b", "c")) == ["b", "c"]


def test_thinkgear_window_satisfies_gateway_keys(tmp_path):
    rng = np.random.default_rng(2)
    df = pd.DataFrame({name: rng.integers(1, 1000, 2) for name in ASIC_BAND_NAMES})
    path = tmp_path / "e.csv"
    df.to_csv(path, index=False)
    window = next(ExportReplaySource(str(path), speed=0, loop=False).stream_windows())
    legacy_keys = {
        "timestamp", "user_id", "device_id", "window_id", "raw_alpha", "raw_theta",
        "alpha_theta_ratio", "contact_quality", "imu_motion", "p_vigilance_drop",
        "blink_count", "emg_power",
    }
    assert legacy_keys <= set(window)
