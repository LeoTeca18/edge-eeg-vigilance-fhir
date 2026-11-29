# Predictive Model Report — Vigilance-Drop Classifier (COG-BCI PVT)

> **DRAFT — to be rewritten by the authors.** All prose below was drafted with AI
> assistance (see `docs/ai_use_statement.md`). Every number is produced by
> `analysis/evaluate_model.py` (seed 42) and stored in `analysis/results/`.

**Status: MODEL NOT VALIDATED.** The behavioural label used for training is the
same in every session of the dataset (Section 3.1). Until the PVT labels are
re-extracted from the raw behavioural files, no performance number in this
report can be read as evidence that the model predicts vigilance drops. The
pipeline (quality gate → session calibration → model → decision layer → FHIR →
MQTT → dashboard) runs end to end; what is not established is that the model
output carries information about the user's vigilance.

Summary of the corrected numbers (Sections 3–5):

| Evaluation | Random Forest | Time-on-task baseline | Trial-position baseline |
|---|---|---|---|
| Participant-wise CV, as reported (28 groups) | AUROC 0.559 [0.506, 0.626] | 0.629 | 1.000 |
| Participant-wise CV, sub-17/27 merged (27 groups) | AUROC 0.512 [0.491, 0.538] | 0.629 [0.626, 0.631] | 1.000 |
| Block permutation test (same recipe, 50 trees) | p = 0.134 | — | — |
| Held-out demo replay (sub-03, sub-23) | AUROC 0.544 [0.481, 0.600] | 0.620 | 1.000 |
| Current artifact on the same replay (in-sample) | AUROC 0.9996 | — | — |

## 1. Purpose

The prototype outputs, for each signal-quality-approved window, a probability of
an upcoming vigilance drop in this session and a binary state (`0` keep going,
`1` consider a pause). It is a wellness/research prototype, not a medical device,
and it makes no diagnostic statement.

## 2. Data, target and model (as built)

- Source: COG-BCI dataset (Hinss et al., 2023), PVT task; local feature file
  `data/cog_bci_pvt_features.csv`: 28 participant IDs, 84 sessions, 7,018 windows,
  2,100 positives (29.9 %).
- Target `vigilance_drop = 1` when at least one valid PVT trial among the next
  five has RT ≥ 0.5 s. The last five trials of each session are dropped.
- Features: 22 spectral features (1–30 Hz) from an 8 s epoch per trial, over
  frontal, central and posterior channel groups (multichannel; not equivalent to
  a single-channel TGAM headband).
- Calibration: per session, z-score against the median / SD of the first 10
  windows; those windows are excluded from training and scoring and return
  `calibrating` online.
- Model: Random Forest (400 trees, `min_samples_leaf=8`, balanced class weights),
  compared with a logistic regression; validation by `GroupKFold` with one fold per
  participant ID; alert threshold 0.537 chosen on the same out-of-fold predictions
  (maximum recall with precision ≥ 40 %).

## 3. Defects found

### 3.1 Defect 1 — the behavioural label is duplicated across all sessions

`analysis/results/label_audit.json`:

| Check | Result |
|---|---|
| Distinct (trial, RT) sequences over 84 sessions | 3 (50 / 30 / 4 sessions) |
| Trials whose RT differs between those 3 sequences | **0** (they differ only in which trial rows are present: 82, 83 or 84 rows) |
| Distinct sets of lapse trials (RT ≥ 0.5 s) | 1: trials 7, 14, 31, 53, 61 in every session |
| Distinct `vigilance_drop` patterns | 1: trials 2–6, 9–13, 26–30, 48–52, 56–60 in every session |
| Label is a deterministic function of the trial index | yes |
| Median pairwise RT correlation between sessions | 1.0 |

In other words there is a single RT vector, repeated in all 84 sessions. The
label therefore says *where in the session a trial is*, not how a given person
responded.

What a model can and cannot learn from this label:

- It **cannot** learn individual lapses: there are none to learn. Every
  participant has the same lapses on the same trials.
- After the 10 calibration windows, the positive class is "the window lies in
  trials 11–13, 26–30, 48–52 or 56–60". The only learnable signal is the position
  in the session. An EEG model can only beat chance by encoding elapsed time
  (slow non-stationarity of the recording, electrode drift, time-on-task trends),
  and any such drift would be rewarded whether or not it relates to vigilance.
- Consequently, neither a positive nor a negative claim is possible: a high score
  would not show vigilance prediction, and a chance-level score does not show that
  the frontal signal carries no vigilance information.

Baselines on the same windows and folds make this explicit (Section 4): a lookup
that only knows the trial index scores AUROC = 1.000; a linear time-on-task model
scores 0.629. Because the RT vector is identical across sessions, the
"previous-trial RT" baseline is also just a function of the trial index and does
not carry individual information either.

Additional points reported by the protocol agent (a05) after inspecting the
notebook and the dataset documentation. **Not re-verified by the model analysis
(the raw EEG and behavioural files are not in this repository); each one must be
checked by the data owner before any metric is reported again:**

1. `data/train_cog_bci_binary.ipynb`, cell 4, `build_session_frame`: epochs are
   anchored on trigger `11` ("PVT trial/ISI start") instead of `13` ("PVT
   stimulus"), per `triggerlist.txt` of Zenodo record 7413650 (v4). The "8 s
   before the stimulus" epoch would then end 2–10 s before the stimulus and include
   the previous response/feedback. Proposed fix:
   `events[events[:, 2] == event_id['13']]`.
2. The length check (stimuli count == PVT rows) cannot detect a wrong behavioural
   file, because every COG-BCI PVT has 90 trials. A guard that fails when RT
   vectors repeat across sessions is provided on the protocol branch
   (`tools/check_labels.assert_unique_rt`).
3. Zenodo DOI 10.5281/zenodo.6874129 points to v1; v4 corrected an electrode name
   and the notebook selects channels by name. The dataset version used must be
   confirmed.
4. Likely cause of Defect 1 (inference, confidence 0.7 per a05): the same
   behavioural file was present in every session folder; the notebook builds the
   per-session path correctly.

### 3.2 Defect 2 — sub-17 and sub-27 are the same recording

`raw_alpha` of sub-17 and sub-27, matched by session and trial, correlates at
r = 0.998 (median |r| over all 378 participant pairs: 0.049; next highest pair:
0.357). With one fold per participant ID, one copy is always in training while
the other is tested, so the Random Forest is scored on a recording it has
memorised.

Fix: sub-17 and sub-27 share one cross-validation group (27 groups); as a
sensitivity check, sub-27 is excluded. Before/after (Random Forest, same
features, same seed; `analysis/results/cv_summary.json`):

| Grouping | Groups | Windows (pos.) | AUROC [95 % CI] | AUPRC [95 % CI] | RF AUROC on sub-17 / sub-27 |
|---|---:|---:|---|---|---|
| Original (as reported) | 28 | 6,178 (1,474) | 0.559 [0.506, 0.626] | 0.317 [0.247, 0.404] | 0.977 / 0.980 |
| sub-17 + sub-27 merged | 27 | 6,178 (1,474) | **0.512 [0.491, 0.538]** | 0.260 [0.237, 0.295] | 0.457 / 0.437 |
| sub-27 excluded | 27 | 5,958 (1,422) | 0.514 [0.493, 0.537] | 0.259 [0.237, 0.293] | 0.457 / — |

Prevalence among scored windows: 0.239 (the AUPRC of a random score).

Thresholded metrics, Random Forest:

| Grouping | Threshold | Precision | Recall | Balanced accuracy |
|---|---:|---:|---:|---:|
| Original, 0.537 (reported) | 0.537 | 40.1 % | 13.7 % | 53.6 % |
| Merged, deployed 0.537 | 0.537 | 29.2 % | 9.0 % | 51.1 % |
| Merged, threshold re-selected on the same OOF | 0.584 | 40.1 % | 4.0 % | 51.1 % |

The reported figures are reproduced exactly (logistic regression: threshold
0.642, precision 41.3 %, recall 2.1 %, balanced accuracy 50.6 %). Most of the
reported above-chance performance came from the duplicated participant.

### 3.3 Defect 3 — the demo artifact is in-sample

`models/vigilance_model.joblib` was fitted on all windows, and the gateway
replays `data/cog_bci_pvt_features.csv`, i.e. its own training data. On the
held-out replay of Section 5 it scores AUROC 0.9996 and recall 100 % only because
it has seen those windows. A held-out artifact replaces it (Section 5).

## 4. Corrected evaluation: model vs. baselines

Same 6,178 windows, same 27 participant folds (sub-17/27 merged), 2,000
participant-level bootstrap resamples for 95 % CIs.

| Scorer | Uses | AUROC [95 % CI] | AUPRC [95 % CI] |
|---|---|---|---|
| Random Forest (current recipe) | 22 EEG features | 0.512 [0.491, 0.538] | 0.260 [0.237, 0.295] |
| Trial-position lookup | trial index only | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| Linear time-on-task | trial index only, logistic | 0.629 [0.626, 0.631] | 0.394 [0.388, 0.401] |
| Previous-trial RT | RT of trial t−1, logistic | 0.487 [0.486, 0.489] | 0.301 [0.300, 0.304] |

Paired differences (same bootstrap resamples):

| Comparison | ΔAUROC [95 % CI] | ΔAUPRC [95 % CI] |
|---|---|---|
| RF − linear time-on-task | −0.116 [−0.136, −0.091] | −0.134 [−0.157, −0.101] |
| RF − previous-trial RT | +0.025 [+0.005, +0.050] | −0.041 [−0.064, −0.008] |
| RF − trial-position lookup | −0.488 [−0.509, −0.462] | −0.740 [−0.763, −0.705] |

**Result: the model does not beat the time-on-task baseline.** It is worse than
a logistic regression on the trial index alone, and its AUROC confidence
interval includes 0.5. The baselines' intervals are narrow because every
participant has the same label and the same RT vector, so a trial-index score is
identical across participants.


### 4.1 Permutation test

Null hypothesis: the alignment between the labels and the EEG windows carries no
information. Within each participant, windows are taken in session/trial order,
cut into blocks of 10 consecutive windows (blocks never cross sessions), and the
block order is shuffled; each participant keeps its own labels and their
short-range autocorrelation. Because refitting the 400-tree forest 200 times does
not fit the time budget on 2 CPUs, the test uses the same recipe with 50 trees and
9 participant-grouped folds (sub-17/27 merged); the observed statistic is computed
with that same configuration (`analysis/results/permutation_test.json`).

| Statistic | Value |
|---|---:|
| Observed pooled OOF AUROC (50 trees, 9 folds) | 0.512 |
| Null mean ± SD (200 permutations) | 0.500 ± 0.012 |
| Null 95th percentile / maximum | 0.521 / 0.537 |
| Permutation p-value, (1 + #null ≥ observed) / (1 + 200) | **0.134** |

**Result: the model's performance does not differ from chance.** The null
distribution is centred on 0.50, which also shows that the evaluation pipeline
itself does not leak (a leaking pipeline would score well above 0.5 on permuted
labels).

## 5. Held-out demonstration artifact

- Reserved participants: **sub-03 and sub-23**, drawn with
  `numpy.random.default_rng(42)` from the participant IDs sorted, excluding
  sub-17 and sub-27 (so the duplicated recording can never be split between
  training and the replay). The draw is seeded and made before any score is seen,
  so the choice cannot be tuned to performance.
- Training: the deployed recipe (same features, calibration, Random Forest) on the
  25 remaining participants; sub-27 is left out of training so one recording is not
  counted twice. 5,519 windows, 1,319 positives.
- Threshold: nested — chosen with the original rule on leave-one-participant-out
  predictions inside the training participants only (inner AUROC 0.514):
  **0.581**. The replay participants are never used to choose it.
- Artifact: `models/vigilance_model_heldout.joblib` (same keys as before, plus
  `trained_on_participants`, `heldout_participants`, `label_warning`, `seed`,
  `sklearn_version`; exposed as `VigilancePredictor.metadata`).
- Replay: `data/demo_replay_heldout.csv`, 499 rows (6 sessions), same columns and
  order as `data/cog_bci_pvt_features.csv`.

Measured through the real demo path (`StreamSimulator` → `VigilancePredictor`,
online calibration; identical to batch scoring, max |Δp| = 1.7e-16). 60
calibration windows, 439 scored windows, 103 positives (prevalence 0.235). CIs
from a bootstrap over the 6 sessions (very small n; indicative only):

| Artifact on the held-out replay | AUROC [95 % CI] | AUPRC [95 % CI] | Precision | Recall | Balanced acc. | Windows ≥ threshold |
|---|---|---|---:|---:|---:|---:|
| Held-out artifact (threshold 0.581) | **0.544 [0.481, 0.600]** | 0.277 [0.233, 0.342] | 50.0 % (5/10) | 4.9 % | 51.7 % | 10 |
| Current artifact, in-sample (0.537) | 0.9996 [0.999, 1.000] | 0.999 [0.996, 1.000] | 93.6 % | 100 % | 99.0 % | 110 |
| Baseline: trial-position lookup | 1.000 | 1.000 | — | — | — | — |
| Baseline: linear time-on-task | 0.620 [0.609, 0.631] | 0.381 [0.351, 0.409] | — | — | — | — |
| Baseline: previous-trial RT | 0.483 [0.478, 0.489] | 0.312 [0.308, 0.316] | — | — | — | — |

Per-session AUROC of the held-out artifact: 0.596, 0.480, 0.599 (sub-03);
0.429, 0.624, 0.591 (sub-23).

Consequence for the live demo: with the held-out artifact, at most 2 consecutive
windows per session exceed the threshold (2 x 8 s = 16 s of signal), so the
30 s persistence rule does not fire an alert during the replay. This is the honest behaviour of the model
on unseen participants; an alert shown in the demo must come from a clearly
labelled synthetic scenario, not from this model.

Integration: `inference.model_path` now points to
`models/vigilance_model_heldout.joblib`. The replay file is selected by
`simulator.input_file` (owned by the acquisition section), which must change to
`"data/demo_replay_heldout.csv"`; with the old full CSV, 25 of the 28 replayed
participant IDs are training participants of the held-out artifact (and sub-27
duplicates one of them), so the demo would again be largely in-sample.

## 6. What stays "model not validated"

- Any statement that the model predicts vigilance drops, lapses or "the need for
  a pause" in a person.
- The 0.537 / 0.581 thresholds and the precision/recall pairs: they are fitted to
  a label that encodes trial position.
- Any comparison between the Random Forest and the logistic regression.
- Transfer to a single-channel frontal headband (TGAM): the features use 20
  channels over three regions.

What can be stated: the pipeline runs end to end on unseen participants with
session calibration, and the evaluation code (participant grouping, baselines,
bootstrap, permutation, held-out artifact) is in place to be re-run as soon as
correct labels exist.

## 7. What only the label re-extraction can resolve

The raw COG-BCI behavioural files are with the data owner (Marcus). Re-extraction
must:

1. Read each session's own `behavioral/PVT.mat` and fail if RT vectors repeat
   across sessions (`tools/check_labels.assert_unique_rt`).
2. Anchor epochs on the PVT stimulus trigger (`13`), not on the trial/ISI start
   (`11`), if confirmed against `triggerlist.txt`.
3. Confirm the Zenodo version (v4, record 7413650, corrected an electrode name).
4. Regenerate `data/cog_bci_pvt_features.csv` and investigate the sub-17/sub-27
   duplication at the source.

Then re-run `python -m analysis.evaluate_model` unchanged. Only those numbers can
replace "model not validated", and only if the model beats the time-on-task
baseline on the same folds.

## 8. Reproducibility

```bash
python -m analysis.evaluate_model                    # all stages, ~50 min on 2 CPUs
python -m analysis.evaluate_model --stage audit      # defects 1-2, seconds
python -m analysis.evaluate_model --stage cv         # Sections 3.2 and 4, ~10 min
python -m analysis.evaluate_model --stage heldout    # Section 5, ~3 min
python -m analysis.evaluate_model --stage permutation  # Section 4.1, ~35 min
python -m pytest -q
```

Environment of the reported run: Python 3.13, scikit-learn 1.9.0, numpy 2.5.5,
pandas 3.1.1, seed 42. Outputs: `analysis/results/label_audit.json`,
`cv_summary.json`, `cv_metrics.csv`, `cv_rf_per_participant_auroc.csv`,
`heldout_demo.json`, `heldout_replay_scores.csv`, `permutation_test.json`.
