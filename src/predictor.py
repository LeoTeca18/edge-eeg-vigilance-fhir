"""Local vigilance-drop inference using the trained scikit-learn model."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Tuple

import joblib
import pandas as pd


EXPECTED_FEATURES: Tuple[str, ...] = (
    "raw_delta",
    "raw_theta",
    "raw_alpha",
    "raw_beta",
    "alpha_theta_ratio",
    "theta_beta_ratio",
    "total_band_power",
    "alpha_channel_std",
    "theta_channel_std",
    "alpha_trend",
    "frontal_delta_power",
    "frontal_theta_power",
    "frontal_alpha_power",
    "frontal_beta_power",
    "central_delta_power",
    "central_theta_power",
    "central_alpha_power",
    "central_beta_power",
    "posterior_delta_power",
    "posterior_theta_power",
    "posterior_alpha_power",
    "posterior_beta_power",
)
VIGILANT_CLASS = 0
VIGILANCE_DROP_CLASS = 1
STATE_LABELS = {
    VIGILANT_CLASS: "vigilant",
    VIGILANCE_DROP_CLASS: "vigilance-drop",
}


@dataclass(frozen=True)
class VigilancePrediction:
    """Model inference result for one signal-quality-approved EEG window."""

    state: int
    state_label: str
    p_vigilance_drop: float


class VigilancePredictor:
    """Loads the persisted binary vigilance model for edge inference.

    The model must have been trained with the spectral feature contract in
    ``EXPECTED_FEATURES``.
    Its probability for class ``1`` (vigilance drop) is the continuous value
    consumed by the existing alert decision engine.
    """

    def __init__(self, model_path: str = "models/vigilance_model.joblib"):
        path = Path(model_path)
        if not path.is_absolute():
            path = Path(__file__).resolve().parent.parent / path
        self.model_path = path

        if not path.is_file():
            raise FileNotFoundError(f"Vigilance model not found: {path}")

        loaded_artifact: Any = joblib.load(path)
        self.decision_threshold = 0.50
        self.baseline_windows = 0
        # Non-model artifact entries (e.g. trained_on_participants,
        # heldout_participants, label_warning) for provenance display/logging.
        self.metadata: Dict[str, Any] = {}
        self._baseline_samples: Dict[Tuple[str, str], list[Dict[str, float]]] = {}

        # Newer COG-BCI artifacts contain deployment metadata.  Earlier plain
        # scikit-learn artifacts remain supported so existing demonstrations do
        # not fail merely because they predate session calibration.
        if isinstance(loaded_artifact, Mapping) and "model" in loaded_artifact:
            self.model = loaded_artifact["model"]
            self.decision_threshold = float(loaded_artifact.get("decision_threshold", 0.50))
            self.baseline_windows = int(loaded_artifact.get("baseline_windows", 0))
            self.metadata = {key: value for key, value in loaded_artifact.items() if key != "model"}
        else:
            self.model = loaded_artifact
        self._validate_model_schema()

    def _validate_model_schema(self) -> None:
        """Fails early when a model was trained with incompatible features."""
        feature_names = tuple(getattr(self.model, "feature_names_in_", ()))
        if feature_names != EXPECTED_FEATURES:
            raise ValueError(
                "The vigilance model must be trained with features "
                f"{EXPECTED_FEATURES}; received {feature_names or 'no named features'}."
            )

        model_classes = set(getattr(self.model, "classes_", ()))
        if not hasattr(self.model, "predict_proba") or model_classes != {
            VIGILANT_CLASS,
            VIGILANCE_DROP_CLASS,
        }:
            raise ValueError(
                "The vigilance model must support predict_proba() and contain exactly "
                "classes 0 (vigilant) and 1 (vigilance drop); "
                f"received {sorted(model_classes)}. Retrain and replace the model artifact."
            )

    def predict(self, window: Dict[str, Any]) -> VigilancePrediction:
        """Returns state and P(class 1: vigilance drop) for one window."""
        try:
            features = pd.DataFrame(
                [{name: float(window[name]) for name in EXPECTED_FEATURES}],
                columns=EXPECTED_FEATURES,
            )
        except KeyError as error:
            raise ValueError(f"EEG window is missing required model feature: {error.args[0]}") from error

        class_index = list(self.model.classes_).index(VIGILANCE_DROP_CLASS)
        calibrated_features = self._apply_session_baseline(features, window)
        if calibrated_features is None:
            return VigilancePrediction(
                state=VIGILANT_CLASS,
                state_label="calibrating",
                p_vigilance_drop=0.0,
            )

        p_drop = float(self.model.predict_proba(calibrated_features)[0][class_index])
        state = int(p_drop >= self.decision_threshold)

        return VigilancePrediction(
            state=state,
            state_label=STATE_LABELS.get(state, "unknown"),
            p_vigilance_drop=p_drop,
        )

    def _apply_session_baseline(
        self, features: pd.DataFrame, window: Dict[str, Any]
    ) -> pd.DataFrame | None:
        """Normalise against the initial usable windows of a session.

        The calibration state is intentionally keyed by participant/session
        metadata when it exists in a replay file, otherwise by user/device for
        live acquisition.  This mirrors the notebook's first-window baseline
        without ever using vigilance labels at inference time.
        """
        if self.baseline_windows <= 0:
            return features

        key = (
            str(window.get("participant_id", window.get("user_id", "unknown-user"))),
            str(window.get("session_id", window.get("device_id", "unknown-session"))),
        )
        samples = self._baseline_samples.setdefault(key, [])
        if len(samples) < self.baseline_windows:
            samples.append(features.iloc[0].to_dict())
            return None

        baseline = pd.DataFrame(samples, columns=EXPECTED_FEATURES)
        centre = baseline.median()
        scale = baseline.std(ddof=0)
        scale = scale.where(scale > centre.abs() * 1e-6, centre.abs() * 1e-6).clip(lower=1e-30)
        return (features - centre) / scale
