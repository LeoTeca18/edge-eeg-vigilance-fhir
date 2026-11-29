"""Tests for tools/check_labels.py (label integrity across sessions)."""

import numpy as np
import pandas as pd
import pytest

from tools.check_labels import (
    LabelIntegrityError, assert_unique_rt, check_rt_uniqueness, compare_rt,
    duplicate_hashes, hash_files, main, rt_from_events,
)


def make_table(n_sub=4, n_ses=3, n_trials=90, seed=0, copy_from=None, drop_first=None):
    """Per-trial table like data/cog_bci_pvt_features.csv.

    copy_from: if given, every session gets the RT vector of that session index.
    drop_first: set of session indices whose trial 0 row is missing (as when the
    EEG epoch before the first stimulus is too short).
    """
    rng = np.random.default_rng(seed)
    rows, vectors = [], []
    for s in range(n_sub):
        for k in range(n_ses):
            vectors.append(np.round(rng.lognormal(np.log(0.33), 0.2, n_trials), 3))
    for idx, (s, k) in enumerate((s, k) for s in range(n_sub) for k in range(n_ses)):
        rt = vectors[copy_from] if copy_from is not None else vectors[idx]
        for t in range(n_trials):
            if drop_first and idx in drop_first and t == 0:
                continue
            rows.append({"participant_id": f"sub-{s + 1:02d}", "session_id": f"ses-S{k + 1}",
                         "trial": t, "reaction_time_s": rt[t]})
    return pd.DataFrame(rows)


def test_independent_sessions_pass():
    rep = assert_unique_rt(make_table())
    assert rep.ok
    assert rep.n_sessions == 12
    assert rep.single_value_trial_frac < 0.1
    assert rep.n_distinct_sequences == 12


def test_reused_rt_vector_fails_even_with_dropped_rows():
    df = make_table(copy_from=0, drop_first={1, 4, 7})
    rep = check_rt_uniqueness(df)
    assert not rep.ok
    n = rep.n_sessions
    assert len(rep.identical_pairs) == n * (n - 1) // 2
    assert rep.single_value_trial_frac == 1.0
    assert rep.n_distinct_sequences == 2  # same vector, two missing-row patterns
    with pytest.raises(LabelIntegrityError):
        assert_unique_rt(df)


def test_single_duplicated_session_is_detected():
    df = make_table()
    a = df[(df.participant_id == "sub-01") & (df.session_id == "ses-S1")].reaction_time_s.values
    mask = (df.participant_id == "sub-03") & (df.session_id == "ses-S2")
    df.loc[mask, "reaction_time_s"] = a
    rep = check_rt_uniqueness(df)
    assert [(p[0], p[1]) for p in rep.identical_pairs] == [("sub-01/ses-S1", "sub-03/ses-S2")]


def test_shifted_copy_is_detected_by_multiset():
    df = make_table(n_sub=2, n_ses=1)
    a = df[df.participant_id == "sub-01"].reaction_time_s.values
    df.loc[df.participant_id == "sub-02", "reaction_time_s"] = np.roll(a, 5)
    rep = check_rt_uniqueness(df)
    assert rep.identical_pairs == []
    assert rep.same_multiset_pairs == [("sub-01/ses-S1", "sub-02/ses-S1")]
    assert not rep.ok


def test_common_lapse_trials_reported():
    df = make_table(copy_from=0)
    df.loc[df.trial == 7, "reaction_time_s"] = 0.61
    rep = check_rt_uniqueness(df, lapse_threshold=0.5)
    assert 7 in rep.common_lapse_trials


def test_duplicate_session_trial_rows_raise():
    df = make_table(n_sub=1, n_ses=1)
    with pytest.raises(ValueError):
        check_rt_uniqueness(pd.concat([df, df.iloc[:1]]))


def test_hash_files_finds_copied_behaviour_files(tmp_path):
    for s, k, content in [(1, 1, b"A"), (1, 2, b"B"), (2, 1, b"A")]:
        d = tmp_path / f"sub-0{s}" / f"ses-S{k}" / "behavioral"
        d.mkdir(parents=True)
        (d / "PVT.mat").write_bytes(content)
    hashes = hash_files(tmp_path)
    assert len(hashes) == 3
    dups = duplicate_hashes(hashes)
    assert len(dups) == 1
    assert sorted(next(iter(dups.values()))) == [
        "sub-01/ses-S1/behavioral/PVT.mat", "sub-02/ses-S1/behavioral/PVT.mat"]
    assert main(["--raw-root", str(tmp_path)]) == 1


def test_rt_from_events_and_compare():
    # 11 = trial/ISI start, 13 = stimulus, 14 = response (COG-BCI triggerlist)
    onsets = [0.0, 3.0, 3.31, 4.0, 9.0, 9.45, 10.0, 12.0, 14.0, 14.29]
    codes = ["11", "13", "14", "11", "13", "14", "11", "13", "13", "14"]
    rt = rt_from_events(onsets, codes)
    assert np.allclose(rt[[0, 1, 3]], [0.31, 0.45, 0.29])
    assert np.isnan(rt[2])  # stimulus without response
    good = compare_rt([0.31, 0.45, np.nan, 0.29], rt)
    assert good["ok"] and good["median_abs_diff_s"] < 1e-9
    bad = compare_rt([0.50, 0.30, 0.40, 0.60, 0.35], [0.31, 0.45, 0.33, 0.29, 0.52])
    assert not bad["ok"]


def test_cli_on_table(tmp_path):
    path = tmp_path / "t.csv"
    make_table().to_csv(path, index=False)
    assert main([str(path)]) == 0
    make_table(copy_from=0).to_csv(path, index=False)
    assert main([str(path)]) == 1
