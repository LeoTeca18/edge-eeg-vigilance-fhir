"""Fast unit tests for analysis/evaluate_model.py (small synthetic frames only)."""

import numpy as np
import pandas as pd
import pytest

from analysis.evaluate_model import (
    DUPLICATE_PAIR,
    FEATURES,
    MERGED_GROUP_NAME,
    add_previous_trial_rt,
    block_permute_labels,
    calibrate_sessions,
    choose_alert_threshold,
    cluster_bootstrap,
    group_folds,
    make_groups,
    out_of_fold_scores,
    select_heldout_participants,
    threshold_metrics,
    time_on_task_scores,
    trial_lookup_scores,
)


def _frame(participants=("sub-01", "sub-02", "sub-03"), sessions=("ses-S1", "ses-S2"), n_trials=20, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for p in participants:
        for s in sessions:
            for t in range(n_trials):
                row = {"participant_id": p, "session_id": s, "trial": t,
                       "reaction_time_s": 0.3 + 0.01 * t, "vigilance_drop": int(t % 5 == 0)}
                row.update({f: float(rng.normal(5.0, 1.0)) for f in FEATURES})
                rows.append(row)
    return pd.DataFrame(rows)


def test_merge_duplicates_puts_sub17_and_sub27_in_one_group():
    ids = ["sub-01", "sub-17", "sub-27", "sub-02"]
    assert list(make_groups(ids, "original")) == ids
    merged = list(make_groups(ids, "merge_duplicates"))
    assert merged == ["sub-01", MERGED_GROUP_NAME, MERGED_GROUP_NAME, "sub-02"]
    with pytest.raises(ValueError):
        make_groups(ids, "nonsense")


def test_merged_group_is_never_split_across_folds():
    ids = np.array(["sub-01", "sub-17", "sub-27", "sub-02", "sub-03"] * 4)
    groups = make_groups(ids, "merge_duplicates")
    for train_idx, test_idx in group_folds(groups):
        in_test = set(ids[test_idx])
        in_train = set(ids[train_idx])
        if in_test & set(DUPLICATE_PAIR):
            assert not in_train & set(DUPLICATE_PAIR)


def test_calibration_uses_first_windows_and_marks_them():
    frame = _frame(n_trials=15)
    out = calibrate_sessions(frame, FEATURES, n_baseline=10)
    assert out.groupby(["participant_id", "session_id"])["is_calibration_window"].sum().eq(10).all()
    first = out.loc[out["is_calibration_window"]].groupby(["participant_id", "session_id"])[FEATURES[0]]
    # Median of the z-scored calibration windows is zero by construction.
    assert np.allclose(first.median().to_numpy(), 0.0, atol=1e-12)


def test_previous_trial_rt_is_causal():
    frame = _frame(participants=("sub-01",), sessions=("ses-S1",), n_trials=5)
    frame = frame.drop(index=2)  # an excluded (error) trial
    out = add_previous_trial_rt(frame).set_index("trial")
    assert np.isnan(out.loc[0, "previous_trial_rt_s"])
    assert out.loc[1, "previous_trial_rt_s"] == pytest.approx(0.30)
    # Trial 2 missing: trial 3 falls back to the last available earlier RT (trial 1).
    assert out.loc[3, "previous_trial_rt_s"] == pytest.approx(0.31)


def test_trial_lookup_baseline_reproduces_a_label_that_only_depends_on_trial():
    train_trials = np.array([0, 1, 2, 0, 1, 2])
    train_y = np.array([1, 0, 0, 1, 0, 0])
    scores = trial_lookup_scores(train_trials, train_y, np.array([0, 1, 2, 7]))
    assert list(scores[:3]) == [1.0, 0.0, 0.0]
    assert scores[3] == pytest.approx(train_y.mean())


def test_time_on_task_baseline_is_monotonic_in_trial():
    trials = np.arange(40)
    y = (trials > 20).astype(int)
    scores = time_on_task_scores(trials, y, np.array([0, 10, 30, 39]))
    assert np.all(np.diff(scores) > 0)


def test_block_permutation_keeps_each_participants_labels():
    frame = _frame(n_trials=23)
    y = frame["vigilance_drop"].to_numpy()
    permuted = block_permute_labels(frame, y, block_len=5, rng=np.random.default_rng(1))
    assert not np.array_equal(permuted, y)
    for _, idx in frame.groupby("participant_id").groups.items():
        assert sorted(permuted[idx]) == sorted(y[idx])
    again = block_permute_labels(frame, y, block_len=5, rng=np.random.default_rng(1))
    assert np.array_equal(permuted, again)


def test_threshold_rule_and_metrics():
    y = np.array([0, 0, 1, 1, 0, 1])
    p = np.array([0.1, 0.2, 0.8, 0.9, 0.7, 0.3])
    threshold = choose_alert_threshold(y, p, min_precision=0.6)
    metrics = threshold_metrics(y, p, threshold)
    assert metrics["precision"] >= 0.6
    assert metrics["tp"] + metrics["fn"] == 3


def test_cluster_bootstrap_perfect_score_has_degenerate_ci():
    y = np.array([0, 1] * 30)
    groups = np.repeat(np.arange(6), 10)
    result = cluster_bootstrap(y, {"perfect": y.astype(float), "flat": np.zeros(60)}, groups, n_boot=50,
                               paired=[("perfect", "flat")])
    assert result["perfect"]["auroc"] == 1.0
    assert result["perfect"]["auroc_ci95"] == [1.0, 1.0]
    assert result["flat"]["auroc"] == 0.5
    assert result["perfect_minus_flat"]["auroc_diff"] == pytest.approx(0.5)


def test_out_of_fold_baselines_share_folds_and_cover_every_row():
    frame = add_previous_trial_rt(_frame())
    frame = frame.dropna(subset=["previous_trial_rt_s"]).reset_index(drop=True)
    folds = group_folds(frame["participant_id"].to_numpy())
    oof = out_of_fold_scores(frame, folds, ("trial_position_lookup", "time_on_task_linear", "previous_trial_rt"))
    assert not oof.isna().any().any()
    # Label depends only on trial here, so the lookup baseline is perfect out of fold.
    from sklearn.metrics import roc_auc_score
    assert roc_auc_score(frame["vigilance_drop"], oof["trial_position_lookup"]) == 1.0


def test_heldout_selection_is_seeded_and_never_uses_the_duplicate_pair():
    participants = [f"sub-{i:02d}" for i in range(1, 30)]
    first = select_heldout_participants(participants, n=2, seed=42)
    assert first == select_heldout_participants(list(reversed(participants)), n=2, seed=42)
    for seed in range(50):
        chosen = select_heldout_participants(participants, n=2, seed=seed)
        assert len(chosen) == 2 and not set(chosen) & set(DUPLICATE_PAIR)


def test_heldout_artifact_and_replay_are_disjoint_from_training():
    """The demo artifact never saw the replay participants; sub-17/27 not split."""
    from analysis.evaluate_model import HELDOUT_ARTIFACT, HELDOUT_REPLAY
    from src.predictor import VigilancePredictor

    if not (HELDOUT_ARTIFACT.is_file() and HELDOUT_REPLAY.is_file()):
        pytest.skip("held-out artifact not generated; run python -m analysis.evaluate_model --stage heldout")
    predictor = VigilancePredictor(str(HELDOUT_ARTIFACT))
    trained = set(predictor.metadata["trained_on_participants"])
    heldout = set(predictor.metadata["heldout_participants"])
    replay = pd.read_csv(HELDOUT_REPLAY)
    source = pd.read_csv(HELDOUT_REPLAY.parent / "cog_bci_pvt_features.csv", nrows=1)

    assert set(replay["participant_id"]) == heldout
    assert not trained & heldout
    assert not heldout & set(DUPLICATE_PAIR)
    assert list(replay.columns) == list(source.columns)
    assert predictor.baseline_windows == 10
