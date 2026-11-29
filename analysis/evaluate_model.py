"""Reproducible, participant-wise evaluation of the COG-BCI vigilance model.

This script re-derives every number reported in ``docs/predictive-model-report.md``
from ``data/cog_bci_pvt_features.csv`` with a fixed seed. It never touches the
runtime pipeline: it only reads the feature CSV, writes JSON/CSV files under
``analysis/results/`` and (stage ``heldout``) a held-out demo artifact plus the
matching replay CSV.

Stages
------
audit        Defect 1 (duplicated behavioural label) and defect 2 (sub-17/sub-27
             duplicated EEG) quantification. Seconds.
cv           Participant-wise cross-validation of the current Random Forest, the
             original logistic regression and three baselines (trial position
             lookup, linear time-on-task, previous-trial RT) on the same windows
             and the same folds, with participant-bootstrap 95% CIs. Run for
             three groupings: original (28 groups), sub-17/sub-27 merged, sub-27
             excluded. About 10 min on 2 CPUs.
permutation  Within-participant block permutation test of the RF. Uses a
             lighter RF (fewer trees) and fewer folds; the observed statistic is
             computed with the same light configuration. About 35 min on 2 CPUs
             with the defaults (200 permutations, 50 trees, 9 folds).
heldout      Trains a demo artifact without two reserved participants, writes
             ``data/demo_replay_heldout.csv`` and measures the artifact on that
             replay through the real ``StreamSimulator`` + ``VigilancePredictor``
             path. About 3 min.

Usage::

    python -m analysis.evaluate_model                 # all stages
    python -m analysis.evaluate_model --stage audit
    python -m analysis.evaluate_model --stage permutation --n-permutations 200
"""

from __future__ import annotations

import argparse
import itertools
import json
import platform
import sys
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Mapping, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.predictor import EXPECTED_FEATURES  # noqa: E402  (path set above)

SEED = 42
DATA_PATH = ROOT / "data" / "cog_bci_pvt_features.csv"
RESULTS_DIR = ROOT / "analysis" / "results"
CURRENT_ARTIFACT = ROOT / "models" / "vigilance_model.joblib"
HELDOUT_ARTIFACT = ROOT / "models" / "vigilance_model_heldout.joblib"
HELDOUT_REPLAY = ROOT / "data" / "demo_replay_heldout.csv"

FEATURES: Tuple[str, ...] = tuple(EXPECTED_FEATURES)
LABEL = "vigilance_drop"
BASELINE_WINDOWS = 10          # same as the notebook / artifact
PVT_LAPSE_SECONDS = 0.5        # same as the notebook
MIN_ALERT_PRECISION = 0.40     # same as the notebook
DUPLICATE_PAIR = ("sub-17", "sub-27")
MERGED_GROUP_NAME = "sub-17+sub-27"
N_HELDOUT = 2

SCORERS = ("random_forest", "logistic_regression", "trial_position_lookup",
           "time_on_task_linear", "previous_trial_rt")


# --------------------------------------------------------------------------
# Data preparation (mirrors data/train_cog_bci_binary.ipynb)
# --------------------------------------------------------------------------
def load_features(path: Path = DATA_PATH) -> pd.DataFrame:
    """Loads the feature CSV sorted by participant, session and trial."""
    frame = pd.read_csv(path)
    return frame.sort_values(["participant_id", "session_id", "trial"], kind="mergesort").reset_index(drop=True)


def calibrate_sessions(frame: pd.DataFrame, features: Sequence[str] = FEATURES,
                       n_baseline: int = BASELINE_WINDOWS) -> pd.DataFrame:
    """Per-session z-score against the first ``n_baseline`` windows (notebook rule).

    Centre = median, scale = population std of the baseline windows, with the
    same relative floor the notebook and ``src/predictor.py`` use. Adds the
    boolean column ``is_calibration_window``.
    """
    output = frame.copy()
    output[list(features)] = output[list(features)].astype(float)
    output["is_calibration_window"] = False
    for _, index in output.groupby(["participant_id", "session_id"], sort=False).groups.items():
        session_index = output.loc[index].sort_values("trial", kind="mergesort").index
        baseline_index = session_index[:n_baseline]
        baseline = output.loc[baseline_index, list(features)]
        centre = baseline.median()
        scale = baseline.std(ddof=0)
        scale = scale.where(scale > centre.abs() * 1e-6, centre.abs() * 1e-6).clip(lower=1e-30)
        output.loc[session_index, list(features)] = (output.loc[session_index, list(features)] - centre) / scale
        output.loc[baseline_index, "is_calibration_window"] = True
    return output


def add_previous_trial_rt(frame: pd.DataFrame) -> pd.DataFrame:
    """Adds ``previous_trial_rt_s``: the RT of the last available earlier trial.

    Only information available *before* the current stimulus is used. When
    trial t-1 is absent from the CSV (it was an error trial and was dropped by
    the notebook) the most recent earlier available RT is used instead.
    """
    output = frame.copy()
    output["previous_trial_rt_s"] = (
        output.sort_values(["participant_id", "session_id", "trial"], kind="mergesort")
        .groupby(["participant_id", "session_id"], sort=False)["reaction_time_s"].shift(1)
    )
    return output


def make_groups(participant_ids: Iterable[str], mode: str = "original") -> np.ndarray:
    """Cross-validation groups.

    ``original``: one group per participant ID (the reported analysis).
    ``merge_duplicates``: sub-17 and sub-27 share one group (defect 2 fix).
    """
    ids = np.asarray(list(participant_ids), dtype=object)
    if mode == "original":
        return ids
    if mode == "merge_duplicates":
        return np.where(np.isin(ids, DUPLICATE_PAIR), MERGED_GROUP_NAME, ids)
    raise ValueError(f"Unknown grouping mode: {mode}")


def prepare_evaluation_frame(raw: pd.DataFrame, grouping: str) -> pd.DataFrame:
    """Calibrated, non-calibration windows with groups for one grouping variant."""
    frame = raw
    if grouping == "exclude_sub27":
        frame = raw.loc[raw["participant_id"] != DUPLICATE_PAIR[1]].reset_index(drop=True)
    frame = add_previous_trial_rt(calibrate_sessions(frame))
    frame = frame.loc[~frame["is_calibration_window"]].reset_index(drop=True)
    group_mode = "merge_duplicates" if grouping == "merge_duplicates" else "original"
    frame["cv_group"] = make_groups(frame["participant_id"], group_mode)
    if frame["previous_trial_rt_s"].isna().any():
        raise ValueError("previous_trial_rt_s is missing on an evaluation window")
    return frame


# --------------------------------------------------------------------------
# Models and baselines
# --------------------------------------------------------------------------
def make_random_forest(n_estimators: int = 400) -> RandomForestClassifier:
    """The deployed model's hyper-parameters (notebook cell 6)."""
    return RandomForestClassifier(n_estimators=n_estimators, min_samples_leaf=8,
                                  class_weight="balanced", n_jobs=-1, random_state=SEED)


def make_logistic_regression() -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(class_weight="balanced", max_iter=2000, random_state=SEED)),
    ])


def trial_lookup_scores(train_trials: np.ndarray, train_y: np.ndarray,
                        test_trials: np.ndarray) -> np.ndarray:
    """Baseline that only knows the trial index: P(label=1 | trial) in training.

    Unseen trial indices receive the training prevalence.
    """
    table = pd.Series(np.asarray(train_y, dtype=float)).groupby(np.asarray(train_trials)).mean()
    prevalence = float(np.mean(train_y))
    return pd.Series(np.asarray(test_trials)).map(table).fillna(prevalence).to_numpy(dtype=float)


def time_on_task_scores(train_trials: np.ndarray, train_y: np.ndarray,
                        test_trials: np.ndarray) -> np.ndarray:
    """Baseline: logistic regression on the trial index only (monotonic time-on-task)."""
    model = make_logistic_regression()
    model.fit(np.asarray(train_trials, dtype=float).reshape(-1, 1), train_y)
    return model.predict_proba(np.asarray(test_trials, dtype=float).reshape(-1, 1))[:, 1]


def previous_rt_scores(train_rt: np.ndarray, train_y: np.ndarray, test_rt: np.ndarray) -> np.ndarray:
    """Baseline: logistic regression on the previous trial's RT only."""
    model = make_logistic_regression()
    model.fit(np.asarray(train_rt, dtype=float).reshape(-1, 1), train_y)
    return model.predict_proba(np.asarray(test_rt, dtype=float).reshape(-1, 1))[:, 1]


def group_folds(groups: np.ndarray, n_splits: int | None = None) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Deterministic GroupKFold folds (leave-one-group-out when n_splits is None)."""
    n_groups = len(np.unique(groups))
    splitter = GroupKFold(n_splits=n_groups if n_splits is None else n_splits)
    dummy = np.zeros(len(groups))
    return list(splitter.split(dummy, dummy, groups))


def out_of_fold_scores(frame: pd.DataFrame, folds: Sequence[Tuple[np.ndarray, np.ndarray]],
                       scorers: Sequence[str] = SCORERS, rf_trees: int = 400,
                       y: np.ndarray | None = None) -> pd.DataFrame:
    """Out-of-fold scores for every scorer on the same windows and folds."""
    X = frame[list(FEATURES)]
    y = frame[LABEL].to_numpy(dtype=int) if y is None else np.asarray(y, dtype=int)
    trials = frame["trial"].to_numpy()
    prev_rt = frame["previous_trial_rt_s"].to_numpy() if "previous_trial_rt_s" in frame else None
    scores = {name: np.full(len(frame), np.nan) for name in scorers}
    for train_idx, test_idx in folds:
        for name in scorers:
            if name == "random_forest":
                model = clone(make_random_forest(rf_trees)).fit(X.iloc[train_idx], y[train_idx])
                scores[name][test_idx] = model.predict_proba(X.iloc[test_idx])[:, 1]
            elif name == "logistic_regression":
                model = clone(make_logistic_regression()).fit(X.iloc[train_idx], y[train_idx])
                scores[name][test_idx] = model.predict_proba(X.iloc[test_idx])[:, 1]
            elif name == "trial_position_lookup":
                scores[name][test_idx] = trial_lookup_scores(trials[train_idx], y[train_idx], trials[test_idx])
            elif name == "time_on_task_linear":
                scores[name][test_idx] = time_on_task_scores(trials[train_idx], y[train_idx], trials[test_idx])
            elif name == "previous_trial_rt":
                scores[name][test_idx] = previous_rt_scores(prev_rt[train_idx], y[train_idx], prev_rt[test_idx])
            else:
                raise ValueError(f"Unknown scorer: {name}")
    return pd.DataFrame(scores)


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def choose_alert_threshold(y_true: np.ndarray, probabilities: np.ndarray,
                           min_precision: float = MIN_ALERT_PRECISION) -> float:
    """Notebook rule: maximise recall subject to precision >= min_precision."""
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    candidates = [(r, t) for p, r, t in zip(precision[:-1], recall[:-1], thresholds) if p >= min_precision]
    if not candidates:
        return 0.50
    return float(max(candidates)[1])


def threshold_metrics(y_true: np.ndarray, probabilities: np.ndarray, threshold: float) -> Dict[str, float]:
    predicted = (np.asarray(probabilities) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, predicted)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def cluster_bootstrap(y: np.ndarray, scores: Mapping[str, np.ndarray], groups: np.ndarray,
                      n_boot: int, seed: int = SEED,
                      paired: Sequence[Tuple[str, str]] = ()) -> Dict[str, Dict[str, object]]:
    """AUROC / AUPRC with 95% percentile CIs from a bootstrap over groups.

    Whole groups (participants, or sessions) are resampled with replacement;
    ``paired`` lists (a, b) score pairs whose AUROC/AUPRC difference a - b is
    bootstrapped on the same resamples.
    """
    y = np.asarray(y, dtype=int)
    groups = np.asarray(groups)
    unique = np.unique(groups)
    members = [np.flatnonzero(groups == g) for g in unique]
    rng = np.random.default_rng(seed)
    draws: Dict[str, Dict[str, List[float]]] = {name: {"auroc": [], "auprc": []} for name in scores}
    diffs: Dict[str, Dict[str, List[float]]] = {f"{a}_minus_{b}": {"auroc": [], "auprc": []} for a, b in paired}
    for _ in range(n_boot):
        idx = np.concatenate([members[i] for i in rng.integers(0, len(unique), len(unique))])
        yb = y[idx]
        if yb.min() == yb.max():
            continue
        sample = {}
        for name, s in scores.items():
            sb = np.asarray(s)[idx]
            sample[name] = (roc_auc_score(yb, sb), average_precision_score(yb, sb))
            draws[name]["auroc"].append(sample[name][0])
            draws[name]["auprc"].append(sample[name][1])
        for a, b in paired:
            key = f"{a}_minus_{b}"
            diffs[key]["auroc"].append(sample[a][0] - sample[b][0])
            diffs[key]["auprc"].append(sample[a][1] - sample[b][1])

    def ci(values: List[float]) -> List[float]:
        return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]

    result: Dict[str, Dict[str, object]] = {}
    for name, s in scores.items():
        result[name] = {
            "auroc": float(roc_auc_score(y, s)), "auroc_ci95": ci(draws[name]["auroc"]),
            "auprc": float(average_precision_score(y, s)), "auprc_ci95": ci(draws[name]["auprc"]),
        }
    for a, b in paired:
        key = f"{a}_minus_{b}"
        result[key] = {
            "auroc_diff": result[a]["auroc"] - result[b]["auroc"], "auroc_diff_ci95": ci(diffs[key]["auroc"]),
            "auprc_diff": result[a]["auprc"] - result[b]["auprc"], "auprc_diff_ci95": ci(diffs[key]["auprc"]),
        }
    for entry in result.values():
        entry["n_bootstrap_used"] = len(next(iter(draws.values()))["auroc"]) if draws else 0
    return result


def per_group_auroc(y: np.ndarray, scores: np.ndarray, groups: np.ndarray) -> Dict[str, float]:
    out = {}
    for g in np.unique(groups):
        mask = np.asarray(groups) == g
        yg = np.asarray(y)[mask]
        out[str(g)] = float(roc_auc_score(yg, np.asarray(scores)[mask])) if yg.min() != yg.max() else float("nan")
    return out


# --------------------------------------------------------------------------
# Permutation test
# --------------------------------------------------------------------------
def block_permute_labels(frame: pd.DataFrame, labels: np.ndarray, block_len: int,
                         rng: np.random.Generator) -> np.ndarray:
    """Permutes labels in contiguous blocks, separately inside each participant.

    Rows of one participant are taken in (session, trial) order and cut into
    consecutive blocks of ``block_len`` windows (blocks never cross sessions);
    block order is shuffled within the participant and the labels are written
    back into the participant's rows in order. Each participant keeps exactly
    its own label multiset and short-range autocorrelation; only the alignment
    between labels and EEG/time is broken.
    """
    labels = np.asarray(labels)
    permuted = labels.copy()
    for _, part in frame.groupby("participant_id", sort=True):
        ordered = part.sort_values(["session_id", "trial"], kind="mergesort").index.to_numpy()
        blocks = []
        for _, sess in part.loc[ordered].groupby("session_id", sort=True):
            idx = sess.index.to_numpy()
            blocks.extend(idx[i:i + block_len] for i in range(0, len(idx), block_len))
        order = rng.permutation(len(blocks))
        permuted[ordered] = np.concatenate([labels[blocks[i]] for i in order])
    return permuted


def permutation_test(frame: pd.DataFrame, n_permutations: int, n_trees: int, n_folds: int,
                     block_len: int, seed: int = SEED) -> Dict[str, object]:
    groups = frame["cv_group"].to_numpy()
    folds = group_folds(groups, n_folds)
    y = frame[LABEL].to_numpy(dtype=int)
    observed = roc_auc_score(y, out_of_fold_scores(frame, folds, ("random_forest",), n_trees)["random_forest"])
    rng = np.random.default_rng(seed)
    null = []
    for i in range(n_permutations):
        y_perm = block_permute_labels(frame, y, block_len, rng)
        s = out_of_fold_scores(frame, folds, ("random_forest",), n_trees, y=y_perm)["random_forest"]
        null.append(float(roc_auc_score(y_perm, s)))
        print(f"  permutation {i + 1}/{n_permutations}: AUROC={null[-1]:.4f}", flush=True)
    null_arr = np.asarray(null)
    return {
        "statistic": "pooled out-of-fold AUROC",
        "observed_auroc": float(observed),
        "null_mean": float(null_arr.mean()), "null_sd": float(null_arr.std(ddof=1)),
        "null_p95": float(np.percentile(null_arr, 95)), "null_max": float(null_arr.max()),
        "p_value": float((1 + np.sum(null_arr >= observed)) / (1 + len(null_arr))),
        "n_permutations": int(n_permutations), "rf_trees": int(n_trees), "n_folds": int(n_folds),
        "block_len_windows": int(block_len), "grouping": "merge_duplicates",
        "null_aurocs": null,
    }


# --------------------------------------------------------------------------
# Held-out demo artifact
# --------------------------------------------------------------------------
def select_heldout_participants(participants: Iterable[str], n: int = N_HELDOUT, seed: int = SEED,
                                excluded: Sequence[str] = DUPLICATE_PAIR) -> List[str]:
    """Seeded random draw among participants with no known duplicate.

    sub-17/sub-27 are never eligible, so the duplicated recording can never be
    split between training and the held-out replay.
    """
    eligible = sorted(p for p in set(participants) if p not in set(excluded))
    rng = np.random.default_rng(seed)
    return sorted(str(p) for p in rng.choice(eligible, size=n, replace=False))


def train_heldout_artifact(raw: pd.DataFrame, heldout: Sequence[str], out_path: Path) -> Dict[str, object]:
    """Trains the deployed RF recipe on all participants except ``heldout``.

    sub-27 is also left out of training (its EEG duplicates sub-17), so one
    recording is not counted twice. The alert threshold is chosen with the
    notebook rule on leave-one-participant-out predictions *inside* the
    training participants only (nested), never on the held-out replay.
    """
    train_raw = raw.loc[~raw["participant_id"].isin(list(heldout) + [DUPLICATE_PAIR[1]])].reset_index(drop=True)
    train = prepare_evaluation_frame(train_raw, "original")
    y = train[LABEL].to_numpy(dtype=int)
    folds = group_folds(train["cv_group"].to_numpy())
    inner = out_of_fold_scores(train, folds, ("random_forest",))["random_forest"].to_numpy()
    threshold = choose_alert_threshold(y, inner)
    model = make_random_forest().fit(train[list(FEATURES)], y)
    artifact = {
        "model": model,
        "decision_threshold": threshold,
        "baseline_windows": BASELINE_WINDOWS,
        "baseline_method": "per_session_zscore",
        "feature_names": list(FEATURES),
        "trained_on_participants": sorted(train["participant_id"].unique().tolist()),
        "heldout_participants": list(heldout),
        "threshold_selection": "nested leave-one-participant-out inside training participants; "
                               "max recall with precision >= 0.40",
        "label_warning": "vigilance_drop in data/cog_bci_pvt_features.csv is a duplicated label "
                         "(identical in all sessions); model not validated",
        "seed": SEED,
        "sklearn_version": sklearn.__version__,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, out_path, compress=3)
    return {
        "artifact": str(out_path.relative_to(ROOT)),
        "decision_threshold": threshold,
        "trained_on_participants": artifact["trained_on_participants"],
        "n_train_windows": int(len(train)), "n_train_positive": int(y.sum()),
        "inner_loso_auroc": float(roc_auc_score(y, inner)),
        "inner_loso_auprc": float(average_precision_score(y, inner)),
        "inner_threshold_metrics": threshold_metrics(y, inner, threshold),
    }


def write_heldout_replay(raw_csv: Path, heldout: Sequence[str], out_path: Path) -> int:
    """Copies the held-out participants' rows, same columns and order as the source CSV."""
    source = pd.read_csv(raw_csv)
    subset = source.loc[source["participant_id"].isin(list(heldout))]
    subset.to_csv(out_path, index=False)
    return int(len(subset))


def replay_through_predictor(artifact_path: Path, replay_csv: Path) -> pd.DataFrame:
    """Scores the replay exactly as the gateway does: StreamSimulator -> VigilancePredictor."""
    from src.predictor import VigilancePredictor
    from src.simulator import StreamSimulator

    predictor = VigilancePredictor(str(artifact_path))
    simulator = StreamSimulator(input_file=str(replay_csv), stream_interval_seconds=0.0, loop_playback=False)
    rows = []
    for window in simulator.stream_windows():
        prediction = predictor.predict(window)
        rows.append({
            "participant_id": window["participant_id"], "session_id": window["session_id"],
            "trial": int(window["trial"]), "p_vigilance_drop": prediction.p_vigilance_drop,
            "state": prediction.state, "state_label": prediction.state_label,
        })
    scored = pd.DataFrame(rows)
    truth = pd.read_csv(replay_csv)[["participant_id", "session_id", "trial", LABEL]]
    merged = scored.merge(truth, on=["participant_id", "session_id", "trial"], how="left", validate="one_to_one")
    merged.attrs["decision_threshold"] = predictor.decision_threshold
    return merged


def summarise_replay(scored: pd.DataFrame, threshold: float, n_boot: int) -> Dict[str, object]:
    live = scored.loc[scored["state_label"] != "calibrating"]
    y = live[LABEL].to_numpy(dtype=int)
    p = live["p_vigilance_drop"].to_numpy()
    sessions = (live["participant_id"] + "/" + live["session_id"]).to_numpy()
    boot = cluster_bootstrap(y, {"model": p}, sessions, n_boot)["model"]
    return {
        "n_windows_scored": int(len(live)), "n_calibration_windows": int(len(scored) - len(live)),
        "n_positive": int(y.sum()), "prevalence": float(y.mean()),
        "auroc": boot["auroc"], "auroc_ci95_session_bootstrap": boot["auroc_ci95"],
        "auprc": boot["auprc"], "auprc_ci95_session_bootstrap": boot["auprc_ci95"],
        "per_session_auroc": per_group_auroc(y, p, sessions),
        "at_artifact_threshold": threshold_metrics(y, p, threshold),
        "n_windows_above_threshold": int((p >= threshold).sum()),
    }


# --------------------------------------------------------------------------
# Stages
# --------------------------------------------------------------------------
def _round(obj, digits: int = 6):
    if isinstance(obj, float):
        return None if np.isnan(obj) else round(obj, digits)
    if isinstance(obj, dict):
        return {str(k): _round(v, digits) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_round(v, digits) for v in obj]
    if isinstance(obj, (np.floating,)):
        return _round(float(obj), digits)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    return obj


def write_json(name: str, payload: Mapping[str, object]) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / name
    path.write_text(json.dumps(_round(dict(payload)), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def stage_audit(raw: pd.DataFrame) -> Dict[str, object]:
    sessions = raw.groupby(["participant_id", "session_id"], sort=True)
    rt_seq = sessions.apply(lambda g: tuple(zip(g["trial"], g["reaction_time_s"])), include_groups=False)
    seq_ids = {seq: i for i, seq in enumerate(sorted(set(rt_seq), key=lambda s: -list(rt_seq).count(s)))}
    seq_members = {f"sequence_{i}": [f"{p}/{s}" for (p, s), v in rt_seq.items() if seq_ids[v] == i]
                   for i in seq_ids.values()}
    # How different are the distinct RT sequences from one another?
    seq_frames = {i: pd.Series(dict(seq)) for seq, i in seq_ids.items()}
    seq_pairs = {}
    for a, b in itertools.combinations(sorted(seq_frames), 2):
        common = seq_frames[a].index.intersection(seq_frames[b].index)
        delta = (seq_frames[a][common] - seq_frames[b][common]).abs()
        seq_pairs[f"sequence_{a}_vs_{b}"] = {
            "common_trials": int(len(common)), "trials_with_different_rt": int((delta > 1e-9).sum()),
            "max_abs_rt_diff_s": float(delta.max()),
        }
    lapse_sets = sessions.apply(lambda g: tuple(g.loc[g["reaction_time_s"] >= PVT_LAPSE_SECONDS, "trial"]),
                                include_groups=False)
    label_sets = sessions.apply(lambda g: tuple(g.loc[g[LABEL] == 1, "trial"]), include_groups=False)
    rt_by_trial = raw.pivot_table(index="trial", columns=["participant_id", "session_id"], values="reaction_time_s")
    # Label is a function of the trial index alone?
    label_given_trial = raw.groupby("trial")[LABEL].agg(["mean", "count"])
    deterministic = bool(((label_given_trial["mean"] == 0) | (label_given_trial["mean"] == 1)).all())

    # Defect 2: raw_alpha correlation between participants, session-matched by trial.
    alpha = raw.pivot_table(index=["session_id", "trial"], columns="participant_id", values="raw_alpha")
    pair_r = {}
    for a, b in itertools.combinations(sorted(alpha.columns), 2):
        rs = []
        for _, block in alpha[[a, b]].groupby(level="session_id"):
            block = block.dropna()
            if len(block) > 10:
                rs.append(np.corrcoef(block[a], block[b])[0, 1])
        pair_r[(a, b)] = float(np.mean(rs))
    abs_r = np.abs(np.asarray(list(pair_r.values())))
    top = sorted(pair_r.items(), key=lambda kv: -abs(kv[1]))[:3]
    return {
        "n_rows": int(len(raw)), "n_participants": int(raw["participant_id"].nunique()),
        "n_sessions": int(len(rt_seq)),
        "defect1_label": {
            "distinct_rt_sequences": int(len(seq_ids)),
            "sessions_per_rt_sequence": {k: len(v) for k, v in seq_members.items()},
            "rt_sequence_members": seq_members,
            "rt_sequence_pairwise_differences": seq_pairs,
            "distinct_lapse_trial_sets": int(lapse_sets.nunique()),
            "lapse_trials": [int(t) for t in lapse_sets.iloc[0]],
            "distinct_label_patterns": int(label_sets.nunique()),
            "positive_trials": [int(t) for t in label_sets.iloc[0]],
            "label_is_deterministic_function_of_trial": deterministic,
            "median_pairwise_rt_correlation_across_sessions": float(
                np.nanmedian(rt_by_trial.corr().to_numpy()[np.triu_indices(rt_by_trial.shape[1], 1)])),
            "positives": int(raw[LABEL].sum()), "prevalence": float(raw[LABEL].mean()),
        },
        "defect2_duplicate_participants": {
            "feature": "raw_alpha, Pearson r per matched session/trial, averaged over 3 sessions",
            "pair": list(DUPLICATE_PAIR), "pair_r": pair_r[DUPLICATE_PAIR],
            "median_abs_r_all_pairs": float(np.median(abs_r)), "n_pairs": int(len(abs_r)),
            "top3_pairs": [{"pair": list(k), "r": v} for k, v in top],
        },
    }


def stage_cv(raw: pd.DataFrame, n_boot: int) -> Tuple[Dict[str, object], pd.DataFrame, pd.DataFrame]:
    summary: Dict[str, object] = {}
    table_rows: List[Dict[str, object]] = []
    per_participant_rows: List[Dict[str, object]] = []
    paired = [("random_forest", "trial_position_lookup"), ("random_forest", "time_on_task_linear"),
              ("random_forest", "previous_trial_rt")]
    for grouping in ("original", "merge_duplicates", "exclude_sub27"):
        print(f"[cv] grouping={grouping}", flush=True)
        frame = prepare_evaluation_frame(raw, grouping)
        groups = frame["cv_group"].to_numpy()
        folds = group_folds(groups)
        scorers = SCORERS if grouping == "original" else tuple(s for s in SCORERS if s != "logistic_regression")
        oof = out_of_fold_scores(frame, folds, scorers)
        y = frame[LABEL].to_numpy(dtype=int)
        boot = cluster_bootstrap(y, {c: oof[c].to_numpy() for c in oof}, groups, n_boot, paired=paired)
        thresholded = {}
        for name in ("random_forest", "logistic_regression"):
            if name in oof:
                thr = choose_alert_threshold(y, oof[name].to_numpy())
                thresholded[name] = {
                    "threshold_selected_on_same_oof": threshold_metrics(y, oof[name].to_numpy(), thr),
                    "at_deployed_threshold_0.537": threshold_metrics(y, oof[name].to_numpy(), 0.5372261937809628),
                }
        rf_by_participant = per_group_auroc(y, oof["random_forest"].to_numpy(), frame["participant_id"].to_numpy())
        summary[grouping] = {
            "n_windows": int(len(frame)), "n_positive": int(y.sum()), "prevalence": float(y.mean()),
            "n_groups": int(len(np.unique(groups))), "n_folds": int(len(folds)),
            "bootstrap": boot, "thresholded": thresholded,
            "rf_per_participant_auroc": rf_by_participant,
        }
        for name in oof:
            row = {"grouping": grouping, "scorer": name, "n_windows": len(frame), "n_positive": int(y.sum()),
                   "n_groups": len(np.unique(groups)),
                   "auroc": boot[name]["auroc"], "auroc_ci95_low": boot[name]["auroc_ci95"][0],
                   "auroc_ci95_high": boot[name]["auroc_ci95"][1],
                   "auprc": boot[name]["auprc"], "auprc_ci95_low": boot[name]["auprc_ci95"][0],
                   "auprc_ci95_high": boot[name]["auprc_ci95"][1], "prevalence": float(y.mean())}
            if name in thresholded:
                t = thresholded[name]["threshold_selected_on_same_oof"]
                row.update({"threshold": t["threshold"], "precision": t["precision"], "recall": t["recall"],
                            "balanced_accuracy": t["balanced_accuracy"]})
            table_rows.append(row)
        for participant, value in rf_by_participant.items():
            per_participant_rows.append({"grouping": grouping, "participant_id": participant, "rf_auroc": value})
    return summary, pd.DataFrame(table_rows), pd.DataFrame(per_participant_rows)


def stage_heldout(raw: pd.DataFrame, n_boot: int) -> Dict[str, object]:
    heldout = select_heldout_participants(raw["participant_id"].unique())
    print(f"[heldout] reserved participants: {heldout}", flush=True)
    training = train_heldout_artifact(raw, heldout, HELDOUT_ARTIFACT)
    n_rows = write_heldout_replay(DATA_PATH, heldout, HELDOUT_REPLAY)
    result: Dict[str, object] = {
        "heldout_participants": heldout,
        "selection_rule": f"numpy default_rng({SEED}).choice over participants sorted by ID, "
                          f"excluding {list(DUPLICATE_PAIR)}",
        "replay_csv": str(HELDOUT_REPLAY.relative_to(ROOT)), "replay_rows": n_rows,
        "training": training, "replay": {},
    }
    for label, artifact in (("heldout_artifact", HELDOUT_ARTIFACT), ("current_artifact_in_sample", CURRENT_ARTIFACT)):
        scored = replay_through_predictor(artifact, HELDOUT_REPLAY)
        result["replay"][label] = summarise_replay(scored, scored.attrs["decision_threshold"], n_boot)
        if label == "heldout_artifact":
            scored.to_csv(RESULTS_DIR / "heldout_replay_scores.csv", index=False)

    # Baselines on the same replay windows, fitted on the artifact's training participants.
    train = prepare_evaluation_frame(
        raw.loc[raw["participant_id"].isin(training["trained_on_participants"])].reset_index(drop=True), "original")
    test = prepare_evaluation_frame(raw.loc[raw["participant_id"].isin(heldout)].reset_index(drop=True), "original")
    y_tr, y_te = train[LABEL].to_numpy(dtype=int), test[LABEL].to_numpy(dtype=int)
    baselines = {
        "trial_position_lookup": trial_lookup_scores(train["trial"], y_tr, test["trial"]),
        "time_on_task_linear": time_on_task_scores(train["trial"], y_tr, test["trial"]),
        "previous_trial_rt": previous_rt_scores(train["previous_trial_rt_s"], y_tr, test["previous_trial_rt_s"]),
    }
    sessions = (test["participant_id"] + "/" + test["session_id"]).to_numpy()
    result["replay"]["baselines_same_windows"] = cluster_bootstrap(y_te, baselines, sessions, n_boot)
    return result


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=["all", "audit", "cv", "permutation", "heldout"], default="all")
    parser.add_argument("--n-bootstrap", type=int, default=2000)
    parser.add_argument("--n-permutations", type=int, default=200)
    parser.add_argument("--perm-trees", type=int, default=50)
    parser.add_argument("--perm-folds", type=int, default=9)
    parser.add_argument("--perm-block-len", type=int, default=10)
    args = parser.parse_args(argv)

    raw = load_features()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    environment = {"python": platform.python_version(), "sklearn": sklearn.__version__,
                   "numpy": np.__version__, "pandas": pd.__version__, "seed": SEED,
                   "data": str(DATA_PATH.relative_to(ROOT))}
    stages = ["audit", "cv", "heldout", "permutation"] if args.stage == "all" else [args.stage]
    if "audit" in stages:
        print(write_json("label_audit.json", {"environment": environment, **stage_audit(raw)}))
    if "cv" in stages:
        summary, table, per_participant = stage_cv(raw, args.n_bootstrap)
        table.round(6).to_csv(RESULTS_DIR / "cv_metrics.csv", index=False)
        per_participant.round(6).to_csv(RESULTS_DIR / "cv_rf_per_participant_auroc.csv", index=False)
        print(write_json("cv_summary.json", {"environment": environment, "n_bootstrap": args.n_bootstrap,
                                             "groupings": summary}))
    if "heldout" in stages:
        print(write_json("heldout_demo.json", {"environment": environment, "n_bootstrap": args.n_bootstrap,
                                               **stage_heldout(raw, args.n_bootstrap)}))
    if "permutation" in stages:
        frame = prepare_evaluation_frame(raw, "merge_duplicates")
        result = permutation_test(frame, args.n_permutations, args.perm_trees, args.perm_folds,
                                  args.perm_block_len)
        print(write_json("permutation_test.json", {"environment": environment, **result}))


if __name__ == "__main__":
    main()
