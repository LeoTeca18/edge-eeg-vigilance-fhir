"""Unit tests for trained-model edge inference."""

from pathlib import Path

import pytest

from src.predictor import EXPECTED_FEATURES, VigilancePredictor


class FakeVigilanceModel:
    """Small deterministic stand-in for the binary trained classifier."""

    feature_names_in_ = EXPECTED_FEATURES
    classes_ = (0, 1)

    def predict(self, features):
        assert list(features.columns) == list(EXPECTED_FEATURES)
        return [1]

    def predict_proba(self, features):
        assert len(features) == 1
        return [[0.20, 0.80]]


def test_predictor_uses_probability_of_binary_vigilance_drop_class(monkeypatch, tmp_path):
    """Class 1 probability is exposed in the gateway's expected 0..1 format."""
    model_file = Path(tmp_path) / "vigilance_model.joblib"
    model_file.touch()
    monkeypatch.setattr("src.predictor.joblib.load", lambda _: FakeVigilanceModel())

    prediction = VigilancePredictor(str(model_file)).predict(
        {feature: 4.0 for feature in EXPECTED_FEATURES}
    )

    assert prediction.state == 1
    assert prediction.state_label == "vigilance-drop"
    assert prediction.p_vigilance_drop == 0.80


class FakeLegacyThreeClassModel(FakeVigilanceModel):
    """Represents the previous artifact that must no longer be accepted."""

    classes_ = (0, 1, 2)


def test_predictor_rejects_legacy_three_class_model(monkeypatch, tmp_path):
    """Prevents a three-class synthetic artifact from entering binary inference."""
    model_file = Path(tmp_path) / "vigilance_model.joblib"
    model_file.touch()
    monkeypatch.setattr("src.predictor.joblib.load", lambda _: FakeLegacyThreeClassModel())

    with pytest.raises(ValueError, match="classes 0 \\(vigilant\\) and 1 \\(vigilance drop\\)"):
        VigilancePredictor(str(model_file))


def test_predictor_exposes_artifact_metadata_without_the_model(monkeypatch, tmp_path):
    """Provenance entries (e.g. held-out participants) are readable; the model is not duplicated."""
    model_file = Path(tmp_path) / "vigilance_model.joblib"
    model_file.touch()
    artifact = {
        "model": FakeVigilanceModel(),
        "decision_threshold": 0.6,
        "baseline_windows": 0,
        "heldout_participants": ["sub-02", "sub-11"],
    }
    monkeypatch.setattr("src.predictor.joblib.load", lambda _: artifact)

    predictor = VigilancePredictor(str(model_file))

    assert predictor.decision_threshold == 0.6
    assert predictor.metadata["heldout_participants"] == ["sub-02", "sub-11"]
    assert "model" not in predictor.metadata
