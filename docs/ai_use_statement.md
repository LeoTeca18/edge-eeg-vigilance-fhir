# AI Tool Use Statement

> **DRAFT — to be rewritten by the authors.** Bullet points only; the final wording, and every item marked `[AUTHORS]`, must be written by the team.

## Tool

- **Tool:** Claude (Anthropic), used through AI agents working on separate branches of this repository.
- **Date of use:** 28/11/2026 (repository audit and correction round). `[AUTHORS: add other dates, if any]`
- **Base commit audited:** `fe8ecf0`.

## Scope of AI assistance

- **Repository audit:** reading the code, configuration, data files and documentation; listing defects for the team to confirm (repeated behavioural labels, duplicated participants, zeroed quality fields in the replay CSV, persistence counted in windows, FHIR validity, local store overwrite, in-sample evaluation).
- **Code for the corrections of this round**, one agent per area:
  - acquisition (headband stream parser, simulator, gateway source selection);
  - signal quality (raw-signal quality checks, quality gate);
  - model evaluation (held-out evaluation, replay file not used for training);
  - decision layer, local storage, MQTT and dashboard;
  - session protocol (vigilance task, label audit);
  - FHIR and LGPD (FHIR builder, CodeSystem and examples, pseudonymisation, this compliance documentation).
- **Integration** of the branches into one (`integration`), done by a coordinating agent: provenance and quality wiring in the gateway, demo configurations (`config/demo_decision_layer.yaml`), README and requirements updates, dashboard fixes found during verification.
- **Demo material outside the repository** (run-book, likely examiner questions, alert wording, slide outline), produced by a separate agent and marked DRAFT.
- **Independent verification:** a separate agent, with no part in the changes, re-computed the key numbers with its own scripts (participant-grouped AUROC, time-on-task baseline, held-out artifact), ran both demos end to end through a broker, and screened the repository for personal data and clinical wording.
- **Tests** accompanying each code change (suite: 30 tests at `fe8ecf0`, 209 after this round).
- **AI-generated files of this round** (for traceability): `src/thinkgear/`, `src/raw_quality.py`, `src/quality_gate.py`, `src/decision_layer.py`, `src/local_store.py`, `src/fhir_builder.py`, `src/privacy.py`, changes to `src/gateway_main.py`, `src/simulator.py`, `src/config_loader.py`, `src/predictor.py`, `dashboard/`, `analysis/`, `tools/`, `protocol/`, `fhir/`, `models/vigilance_model_heldout.joblib`, `data/demo_replay_heldout.csv`, `config/`, all new tests, and the documents under `docs/` touched in this round.
- **Drafting of prompts** for the agents (task descriptions and shared rules).
- **Regulatory and standards look-ups** (LGPD, Anvisa RDC 657/2022 and 751/2022, FDA General Wellness guidance, HL7 FHIR, LOINC): sources and literal quotes are listed in `docs/lgpd_compliance.md`; items that could not be checked are marked INFERENCE.

## What AI was not used for

- `[AUTHORS: e.g. the report text and slides, study design decisions, collection of data from volunteers, the final choice of legal basis — confirm or correct]`

## How outputs were checked

- Automated: the full test suite passes on each branch (`python -m pytest -q`); FHIR payloads are re-parsed with the `fhir.resources.R4B` models in the tests.
- Not done in this round: validation with the official HL7 FHIR Validator.
- `[AUTHORS: describe human review — who reviewed which branch, what was changed or rejected, how merge conflicts were resolved]`

## Responsibility

- `[AUTHORS: statement that the authors reviewed, understood and take responsibility for all submitted code and text]`
