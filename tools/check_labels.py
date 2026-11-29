#!/usr/bin/env python3
"""Label integrity checks for per-trial PVT reaction times.

Fails when different sessions carry the same reaction-time (RT) sequence,
which is the signature of a behavioural file being reused across sessions
(see docs/label_audit.md, defect 1).

Checks on a per-trial table (one row per trial, e.g. data/cog_bci_pvt_features.csv):
  1. ``identical_pairs``: pairs of sessions whose RTs agree on >= ``max_match_frac``
     of their common trial indices (default 0.9, with >= ``min_overlap`` common trials).
  2. ``same_multiset_pairs``: pairs whose sorted RT values are identical
     (catches shifted or re-ordered copies).
  3. ``single_value_trial_frac``: fraction of trial indices at which all
     sessions share one RT value (1.0 = one RT vector for the whole dataset).
  4. ``common_lapse_trials``: trial indices that are lapses in every session.

Raw-file checks, for the person who holds the COG-BCI archives:
  * ``hash_files``: SHA-256 of every behavioural file; duplicates across sessions fail.
  * ``rt_from_events``: RT recomputed from EEG trigger annotations
    (stimulus code -> next response code), independent of the behavioural file,
    and ``compare_rt``: agreement between behavioural and EEG-derived RTs.

CLI::

    python tools/check_labels.py data/cog_bci_pvt_features.csv
    python tools/check_labels.py --raw-root /path/to/COG-BCI --pattern "sub-*/ses-*/behavioral/PVT.mat"

Exit code 1 when a check fails.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np
import pandas as pd


class LabelIntegrityError(AssertionError):
    """Raised when sessions share reaction-time sequences or files."""


@dataclass
class RTUniquenessReport:
    n_sessions: int
    n_trials: int
    identical_pairs: list = field(default_factory=list)
    same_multiset_pairs: list = field(default_factory=list)
    single_value_trial_frac: float = 0.0
    n_distinct_sequences: int = 0
    common_lapse_trials: list = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.identical_pairs and not self.same_multiset_pairs

    def summary(self) -> dict:
        d = asdict(self)
        d["ok"] = self.ok
        d["n_identical_pairs"] = len(self.identical_pairs)
        d["n_same_multiset_pairs"] = len(self.same_multiset_pairs)
        d["identical_pairs"] = self.identical_pairs[:3]
        d["same_multiset_pairs"] = self.same_multiset_pairs[:3]
        return d


def _session_key(row_key) -> str:
    return "/".join(str(k) for k in (row_key if isinstance(row_key, tuple) else (row_key,)))


def check_rt_uniqueness(
    df: pd.DataFrame,
    session_cols: Sequence[str] = ("participant_id", "session_id"),
    trial_col: str = "trial",
    rt_col: str = "reaction_time_s",
    decimals: int = 6,
    max_match_frac: float = 0.9,
    min_overlap: int = 10,
    lapse_threshold: Optional[float] = 0.5,
) -> RTUniquenessReport:
    """Compare per-trial RT sequences between sessions.

    ``rt_col`` units are whatever the table uses; ``lapse_threshold`` must use
    the same unit (0.5 for seconds, 500 for milliseconds; None to skip).
    """
    missing = [c for c in (*session_cols, trial_col, rt_col) if c not in df.columns]
    if missing:
        raise KeyError(f"missing columns: {missing}")
    work = df[[*session_cols, trial_col, rt_col]].copy()
    work[rt_col] = pd.to_numeric(work[rt_col], errors="coerce").round(decimals)
    dup = work.duplicated([*session_cols, trial_col])
    if dup.any():
        raise ValueError(f"{int(dup.sum())} duplicated (session, trial) rows")
    wide = work.pivot_table(index=list(session_cols), columns=trial_col, values=rt_col,
                            aggfunc="first")
    keys = [_session_key(k) for k in wide.index]
    values = wide.to_numpy(dtype=float)
    finite = np.isfinite(values)

    report = RTUniquenessReport(n_sessions=len(keys), n_trials=wide.shape[1])

    # 1. element-wise identical on common trials
    for i, j in itertools.combinations(range(len(keys)), 2):
        common = finite[i] & finite[j]
        n = int(common.sum())
        if n < min_overlap:
            continue
        frac = float(np.mean(values[i, common] == values[j, common]))
        if frac >= max_match_frac:
            report.identical_pairs.append((keys[i], keys[j], round(frac, 4), n))

    # 2. identical sorted multiset (order-insensitive copy)
    by_multiset: dict[tuple, list[str]] = {}
    for k, row, fin in zip(keys, values, finite):
        if fin.sum() >= min_overlap:
            by_multiset.setdefault(tuple(np.sort(row[fin])), []).append(k)
    for group in by_multiset.values():
        for a, b in itertools.combinations(group, 2):
            report.same_multiset_pairs.append((a, b))

    # 3. per-trial distinct values across sessions
    if len(keys) > 1:
        nunique = wide.nunique(axis=0, dropna=True)
        counts = wide.notna().sum(axis=0)
        eligible = counts >= 2
        report.single_value_trial_frac = (
            float((nunique[eligible] == 1).mean()) if eligible.any() else 0.0)
    # Exact sequences including which trials are missing (NaN -> None).
    report.n_distinct_sequences = len({
        json.dumps([v if f else None for v, f in zip(row, fin)])
        for row, fin in zip(values.tolist(), finite.tolist())})

    # 4. lapse positions shared by every session
    if lapse_threshold is not None and len(keys) > 1:
        lapse = (values >= lapse_threshold) & finite
        observed = finite.any(axis=0)
        all_lapse = lapse.sum(axis=0) == finite.sum(axis=0)
        cols = list(wide.columns)
        report.common_lapse_trials = [cols[c] for c in range(len(cols))
                                      if observed[c] and all_lapse[c] and lapse[:, c].any()]
    return report


def assert_unique_rt(df: pd.DataFrame, **kwargs) -> RTUniquenessReport:
    """Raise ``LabelIntegrityError`` if any two sessions share their RTs."""
    report = check_rt_uniqueness(df, **kwargs)
    if not report.ok:
        raise LabelIntegrityError(
            f"{len(report.identical_pairs)} session pairs with identical RT sequences and "
            f"{len(report.same_multiset_pairs)} with identical RT multisets "
            f"(of {report.n_sessions} sessions; single-value trial fraction "
            f"{report.single_value_trial_frac:.2f}). First: "
            f"{(report.identical_pairs or report.same_multiset_pairs)[:3]}")
    return report


# ---------------------------------------------------------------------------
# Raw-file checks
# ---------------------------------------------------------------------------
def hash_files(root: Path, pattern: str = "sub-*/ses-*/behavioral/PVT.mat") -> dict[str, str]:
    """Return {relative_path: sha256} for every file matching ``pattern``."""
    root = Path(root)
    out = {}
    for path in sorted(root.glob(pattern)):
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        out[path.relative_to(root).as_posix()] = h.hexdigest()
    return out


def duplicate_hashes(hashes: dict[str, str]) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}
    for p, h in hashes.items():
        groups.setdefault(h, []).append(p)
    return {h: ps for h, ps in groups.items() if len(ps) > 1}


def rt_from_events(onsets_s: Iterable[float], codes: Iterable[str],
                   stimulus_code: str = "13", response_code: str = "14") -> np.ndarray:
    """RT (s) per stimulus from trigger annotations: next response after each stimulus.

    COG-BCI ``triggerlist.txt`` (Zenodo record 7413650): 13 = PVT Stimulus,
    14 = PVT Response, 11 = PVT Trial/ISI Start.  A stimulus followed by
    another stimulus (or nothing) before a response yields NaN.
    """
    onsets = np.asarray(list(onsets_s), dtype=float)
    labels = [str(c).strip() for c in codes]
    order = np.argsort(onsets, kind="stable")
    onsets = onsets[order]
    labels = [labels[i] for i in order]
    rts = []
    pending: Optional[float] = None
    for t, c in zip(onsets, labels):
        if c == stimulus_code:
            if pending is not None:
                rts.append(np.nan)
            pending = t
        elif c == response_code and pending is not None:
            rts.append(t - pending)
            pending = None
    if pending is not None:
        rts.append(np.nan)
    return np.asarray(rts, dtype=float)


def compare_rt(rt_behaviour_s: Sequence[float], rt_eeg_s: Sequence[float],
               tol_s: float = 0.02) -> dict:
    """Agreement between behavioural-file RTs and EEG-trigger RTs of one session."""
    a = np.asarray(rt_behaviour_s, dtype=float)
    b = np.asarray(rt_eeg_s, dtype=float)
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3:
        return {"n": int(m.sum()), "len_behaviour": len(rt_behaviour_s),
                "len_eeg": len(rt_eeg_s), "pearson_r": None,
                "median_abs_diff_s": None, "frac_within_tol": None, "ok": False}
    diff = np.abs(a[m] - b[m])
    r = float(np.corrcoef(a[m], b[m])[0, 1]) if np.std(a[m]) > 0 and np.std(b[m]) > 0 else None
    frac = float(np.mean(diff <= tol_s))
    return {"n": int(m.sum()), "len_behaviour": len(rt_behaviour_s), "len_eeg": len(rt_eeg_s),
            "pearson_r": r, "median_abs_diff_s": float(np.median(diff)),
            "frac_within_tol": frac,
            "ok": bool(len(rt_behaviour_s) == len(rt_eeg_s) and frac >= 0.9)}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("csv", nargs="?", help="per-trial table (e.g. data/cog_bci_pvt_features.csv)")
    p.add_argument("--rt-col", default="reaction_time_s")
    p.add_argument("--trial-col", default="trial")
    p.add_argument("--session-cols", default="participant_id,session_id")
    p.add_argument("--lapse-threshold", type=float, default=0.5)
    p.add_argument("--raw-root", default=None, help="root of extracted COG-BCI archives")
    p.add_argument("--pattern", default="sub-*/ses-*/behavioral/PVT.mat")
    args = p.parse_args(argv)
    failed = False
    if args.csv:
        df = pd.read_csv(args.csv)
        rep = check_rt_uniqueness(df, session_cols=tuple(args.session_cols.split(",")),
                                  trial_col=args.trial_col, rt_col=args.rt_col,
                                  lapse_threshold=args.lapse_threshold)
        print(json.dumps({"table": args.csv, **rep.summary()}, indent=2, default=str))
        failed |= not rep.ok
    if args.raw_root:
        hashes = hash_files(Path(args.raw_root), args.pattern)
        dups = duplicate_hashes(hashes)
        print(json.dumps({"raw_root": args.raw_root, "n_files": len(hashes),
                          "n_duplicate_groups": len(dups),
                          "duplicate_groups": {h[:12]: ps for h, ps in dups.items()}},
                         indent=2))
        failed |= bool(dups) or not hashes
    if not args.csv and not args.raw_root:
        p.error("give a CSV and/or --raw-root")
    print("FAIL" if failed else "OK", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
