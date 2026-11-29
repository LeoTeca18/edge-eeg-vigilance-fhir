"""End-to-end checks of the two demo configurations (no broker needed)."""
import yaml

from tests.test_thinkgear_gateway import REPO_ROOT, _FakePublisher, _FakeStore, _component
import src.gateway_main as gateway


def _run(tmp_path, monkeypatch, config_name, n):
    monkeypatch.chdir(REPO_ROOT)
    monkeypatch.setattr(gateway, "LocalFhirStore", _FakeStore)
    monkeypatch.setattr(gateway, "MqttPublisher", _FakePublisher)
    _FakeStore.instances.clear()
    cfg = yaml.safe_load((REPO_ROOT / "config" / config_name).read_text())
    cfg["simulator"]["stream_interval_seconds"] = 0
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg))
    gateway.run_pipeline(config_path=str(path), max_windows=n)
    return [r for r in _FakeStore.instances[-1].rows if r.get("resourceType") == "Observation"]


def _alerts(observations):
    return [o for o in observations if (_component(o, "alert-triggered") or {}).get("valueBoolean")]


def test_default_demo_is_out_of_sample_replay(tmp_path, monkeypatch):
    cfg = yaml.safe_load((REPO_ROOT / "config" / "config.yaml").read_text())
    assert cfg["simulator"]["input_file"] == "data/demo_replay_heldout.csv"
    assert cfg["inference"]["model_path"] == "models/vigilance_model_heldout.joblib"
    observations = _run(tmp_path, monkeypatch, "config.yaml", 60)
    assert all(any(t["code"] == "session-replay" for t in o["meta"]["tag"]) for o in observations)


def test_decision_layer_demo_fires_and_is_labelled_simulated(tmp_path, monkeypatch):
    observations = _run(tmp_path, monkeypatch, "demo_decision_layer.yaml", 120)
    assert _alerts(observations), "scripted scenario must exercise the alert path"
    for o in observations:
        assert any(t["code"] == "simulated" for t in o["meta"]["tag"])
        assert any(s.get("code") == "HTEST" for s in o["meta"].get("security", []))


def test_calibration_windows_report_no_probability(tmp_path, monkeypatch):
    observations = _run(tmp_path, monkeypatch, "config.yaml", 12)
    first = _component(observations[0], "p-vigilance-drop")
    assert "valueQuantity" not in first
    assert first["dataAbsentReason"]["coding"][0]["code"] == "temp-unknown"
    state = _component(observations[0], "model-vigilance-state")
    assert state["valueCodeableConcept"]["coding"][0]["code"] == "calibrating"
    # after the 10-window baseline the model reports a probability
    assert "valueQuantity" in _component(observations[11], "p-vigilance-drop")


def test_simulated_scenario_is_reproducible(tmp_path, monkeypatch):
    first = [i for i, o in enumerate(_run(tmp_path, monkeypatch, "demo_decision_layer.yaml", 120))
             if (_component(o, "alert-triggered") or {}).get("valueBoolean")]
    second = [i for i, o in enumerate(_run(tmp_path, monkeypatch, "demo_decision_layer.yaml", 120))
              if (_component(o, "alert-triggered") or {}).get("valueBoolean")]
    assert first and first == second
    print("alert windows (0-based):", first)
