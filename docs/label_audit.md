# Label audit — COG-BCI PVT reaction times (defect 1)

> DRAFT — to be rewritten by the authors. Technical audit; prose sections must be rewritten before they go into the report or slides.

Scope: `data/cog_bci_pvt_features.csv` (commit `fe8ecf0`) and the notebook that produced it, `data/train_cog_bci_binary.ipynb`.
Cell numbers below are 0-based nbformat indices; line numbers are 1-based within the cell source.

## 1. What the CSV shows (measured, reproducible)

Command: `python tools/check_labels.py data/cog_bci_pvt_features.csv` (exit code 1).

| check | result |
|---|---|
| sessions / participants / rows | 84 / 28 / 7,018 |
| session pairs with identical RTs on all common trials | **3,486 of 3,486** (all pairs, 100 % match on 82–84 common trials) |
| trial indices where all sessions share one RT value | **100 %** (`single_value_trial_frac = 1.0`) |
| distinct sequences | 3, which differ only in which leading rows are missing: trial 0 is missing in 34 sessions, trials 0–1 in 4 sessions |
| trials that are lapses (RT ≥ 0.5 s) in every session | 7, 14, 31, 53, 61 |
| `vigilance_drop` positives per session | 25 of 83–84 in every session |
| distinct `raw_alpha` values | 7,018 (EEG features do differ per session) |

Interpretation:

- There is **one RT vector of 90 trials** in the whole dataset, copied into every session. The "3 sequences" are artefacts of row dropping, not three sources.
- Which rows are dropped depends on the EEG file (cell 4, line 76: `start < 0` when the first trigger is less than 8 s after the recording start). So the EEG side is read per session, and only the behavioural side is shared.
- Consequence: `future_lapse_risk` / `vigilance_drop` is a fixed function of the trial index, the same for all 84 sessions. It does not describe the behaviour of any participant, and any model result trained on it (notebook cell 6 output; `docs/predictive-model-report.md`) has no behavioural meaning until the extraction is redone.

## 2. What the code does (read line by line)

| where | code | finding |
|---|---|---|
| cell 3, l. 5, 19 | `COG_BCI_DIR = PROJECT_DIR / 'data'`; `sorted(COG_BCI_DIR.glob('sub-*'))` | participants found on disk: sub-01 … sub-29 without sub-09 (cell 3 output) |
| cell 5, l. 2–4 | loop over `participant_dir` × `ses-*`, calls `build_session_frame` | correct loop; the session folder is passed in |
| cell 4, l. 51–52 | `session_dir / 'eeg' / 'PVT.set'`, `session_dir / 'behavioral' / 'PVT.mat'` | path is built **per session**, not fixed |
| cell 4, l. 1–5, 56 | `loadmat(...)['PVT']`, fields `reaction_times`, `error_trial` | reads whatever file sits in that folder; no provenance check (hash, participant/session field inside the file) |
| cell 4, l. 68–69 | `if len(stimulus_events) != len(reaction_times): raise` | the only consistency check. **It cannot catch a wrong file**: the COG-BCI PVT has a fixed 90 trials per session (Hinss et al., 2023, Methods), so a copied file always has the right length |
| cell 4, l. 73 | `zip(stimulus_events, reaction_times, error_trials)` | pairing by order within the session; correct only if both come from the same session |
| cell 4, l. 66–67 | `stimulus_events = events[events[:, 2] == event_id['11']]` | **separate bug, see §4**: code 11 is "PVT Trial/ISI Start", not the stimulus (13) |

Diagnosis:

1. The notebook as committed does **not** contain a fixed path, a loop over a single file or a cross-session merge on the trial index. Run on correct per-session files, it would produce per-session RTs. Confidence: **high (0.9)**. Residual doubt: the CSV may have been produced by an earlier version of the notebook; the saved outputs (cell 5: 25 positives per session) match the CSV, which argues against this.
2. **Most probable cause: the same behavioural file sits in every `sub-XX/ses-SY/behavioral/` folder on the machine that ran the notebook.** Examples: one `PVT.mat` copied into the tree when it was first built (cell 0, l. 5 says the pipeline was first run "with only `sub-01`"), or a conversion script outside the notebook that wrote one input to every output path. INFERENCE (confidence 0.7).
   - Support for a conversion step outside the notebook: the dataset paper says "the behavioral output of the N-Back, Flanker and PVT tasks is saved in Tables" (Hinss et al., 2023, Data Records), while the notebook reads a MATLAB struct with fields `reaction_times` / `error_trial`. INFERENCE (confidence medium): `scipy.io.loadmat` cannot open MATLAB `table` objects, so someone probably converted the files, and that conversion is the first place to look.
3. Alternative: the public archive itself has identical PVT behavioural files. INFERENCE (confidence < 0.1). Against it: the paper reports a session effect on PVT RT (session 3 vs session 2, t(28) = −2.31, p < 0.05) and effects of time-on-task and ISI on RT. Those effects cannot exist if every session has the same vector. Not checked against the archive itself (1.1 GB per participant; the download host is blocked from this environment).

## 3. Dataset facts checked

- Hinss MF, Jahanpour ES, Somon B, Pluchon L, Dehais F, Roy RN. Open multi-session and multi-task EEG cognitive dataset for passive brain-computer interface applications. *Scientific Data* 2023;10:85. doi:[10.1038/s41597-022-01898-y](https://doi.org/10.1038/s41597-022-01898-y) (PMID 36765121, checked on PubMed). The dataset is cited there under the concept DOI 10.5281/zenodo.6874128.
- PVT in COG-BCI (paper, Methods): a 10-minute task; ISI 2–10 s; a timer appears and is stopped with the space bar; the RT is then shown for 500 ms; **90 trials per session**.
- Zenodo [record 6874129](https://zenodo.org/records/6874129) = **version 1** (21 Jul 2022), CC BY 4.0, 29 participants × 3 sessions, one `sub-XX.zip` (~1.1 GB) per participant, plus `COG-BCI_info.pdf`, `notebook.mat`, `triggerlist.txt`. The page says a newer version exists.
- Zenodo [record 7413650](https://zenodo.org/record/7413650) = **version 4** (8 Dec 2022): "version 4 corrected an electrode name mismatch"; it adds `KSS.txt` and `RSME.txt`. **Check which version Marcus downloaded**, because the notebook picks channels by name (cell 3, l. 12–17).
- PVT trigger codes (`triggerlist.txt`, v4): 10 PVT Start · **11 PVT Trial/ISI Start** · 12 PVT ISI Error · **13 PVT Stimulus** · **14 PVT Response** · 15 PVT End.
- Folder layout per participant/session: the paper shows it only as a figure (Fig. 25, "Exemplary folder tree … BIDS structure"), and `COG-BCI_info.pdf` could not be parsed here. The paths `sub-XX/ses-SY/eeg/PVT.set` and `sub-XX/ses-SY/behavioral/PVT.mat` come from the notebook and are **not verified** against the archive. Step 1 below verifies them.

## 4. SEPARATE BUG FOUND WHILE AUDITING (OWNER: a03-model, NOTEBOOK)

**THE EEG EPOCH IS ANCHORED TO CODE 11 ("TRIAL/ISI START"), NOT TO CODE 13 ("STIMULUS").** Cell 4, l. 67. In the PVT the ISI (2–10 s) runs between code 11 and code 13, so the "8 s before the stimulus" window actually ends 2–10 s before the stimulus. It also contains the previous stimulus, response and feedback (motor and visual activity).
**FIX:** `stimulus_events = events[events[:, 2] == event_id['13']]`, and keep the count check against the 90 behavioural rows. Confidence that 11 ≠ stimulus: high (verified in the v4 trigger list); that v1 uses the same codes: INFERENCE (confidence medium-high). Marcus should check it with `unzip -p` of `triggerlist.txt` from the version he holds.

## 5. Step-by-step re-extraction (for Marcus)

1. **Record provenance.** Write down the Zenodo record and version (6874129 = v1 or 7413650 = v4) and the size and SHA-256 of every `sub-XX.zip`. If it is v1, download v4 (electrode name fix).
2. **Look inside one archive before extracting:** `unzip -l sub-02.zip | grep -i -E "pvt|behav"`. Note the real name and format of the PVT behavioural file (MATLAB table? CSV? struct?) and write it into this document.
3. **Extract each archive into its own clean folder** (`unzip -q sub-XX.zip -d COG-BCI/`), with no manual copying of `behavioral/` folders. Never reuse the `sub-01` tree as a template.
4. **Hash check of the raw files** (must pass before any feature extraction):
   `python tools/check_labels.py --raw-root COG-BCI --pattern "sub-*/ses-*/behavioral/PVT.mat"` (adjust the pattern to the real file name from step 2).
   Pass = every file has a distinct SHA-256 (exit 0). Duplicates are listed by group.
5. **If a conversion to `.mat` struct is needed**, do it per session in one script that writes the source path and the source SHA-256 into the output. Then re-run step 4 on the converted files.
6. **Independent cross-check from the EEG triggers** (does not use the behavioural file):
   ```python
   import mne
   from tools.check_labels import rt_from_events, compare_rt
   raw = mne.io.read_raw_eeglab(session_dir / "eeg" / "PVT.set", preload=False, verbose=False)
   rt_eeg = rt_from_events(raw.annotations.onset, raw.annotations.description,
                           stimulus_code="13", response_code="14")
   print(compare_rt(reaction_times, rt_eeg))   # reaction_times from the behavioural file, in s
   ```
   Pass per session: same length (90), ≥ 90 % of trials within 20 ms (`ok: True`). The 20 ms tolerance is an INFERENCE (confidence medium): the triggers and the behavioural log come from the same task PC, so they should agree to within a few frames. If the behavioural file cannot be read or trusted, use `rt_eeg` as the label source and write `label_source = "eeg_triggers"` in the CSV.
7. **Fix the epoch anchor** (§4; a03 edits the notebook): code 13, not 11.
8. **Add a guard cell to the notebook**, right after the `df = pd.concat(...)` line (cell 5, l. 11):
   ```python
   from tools.check_labels import assert_unique_rt
   assert_unique_rt(df)   # raises LabelIntegrityError if two sessions share RTs
   ```
   Also add a `behaviour_sha256` column per session to the CSV (provenance).
9. **Regenerate** `data/cog_bci_pvt_features.csv` and run
   `python tools/check_labels.py data/cog_bci_pvt_features.csv` → must exit 0, with `single_value_trial_frac` close to 0 and an empty `common_lapse_trials`.
   Sanity checks (INFERENCE, as plausibility checks only): median RT differs between sessions; the number of lapses per session varies (including zero); lapse positions differ.
10. **Retrain and re-evaluate** (a03). Until then, every number in `docs/predictive-model-report.md` and every demo claim based on the model should be marked as computed on a defective label.

## 6. Reusable check

`tools/check_labels.py` (tests: `tests/test_check_labels.py`):

- `check_rt_uniqueness(df, ...)` → report; `assert_unique_rt(df)` raises `LabelIntegrityError` when any two sessions have ≥ 90 % identical RTs on ≥ 10 common trials, or identical sorted RT multisets (shifted or re-ordered copies).
- `hash_files(root, pattern)` / `duplicate_hashes(...)`: duplicate raw behavioural files.
- `rt_from_events(onsets, codes)` / `compare_rt(...)`: behavioural file vs EEG trigger RTs.
- CLI exit code 1 on failure, so it can run in CI or in a pre-training cell.
