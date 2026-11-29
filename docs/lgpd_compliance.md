# LGPD Compliance and Regulatory Framing (Brazilian Federal Law No. 13.709/2018)

> **DRAFT — to be rewritten by the authors.**
> Technical triage prepared for the team's decision. It is **not legal advice**; open points are listed for the professor / Unisinos.
>
> **Project:** BrainPause — edge pipeline for a single-channel consumer headband (research question: vigilance-drop detection; model not validated), with FHIR Observations
> **Context:** Seminar, *Applied Computing in Healthcare* (PPGCA–Unisinos), 2026
> **Convention:** statutory quotes are English translations of the official Brazilian Portuguese text at the URL given; "Our reading" marks interpretation; **INFERENCE (confidence X)** marks what was not verified against a source. Sources accessed 28/11/2026.

---

## 1. Data classification

| Item | The text says (English translation) | Our reading |
|---|---|---|
| Personal data — Art. 5, I | "information related to an identified or identifiable natural person" | Telemetry linked to a pseudonym (P01…) is still personal data: the team holds the name↔ID table. |
| Sensitive data — Art. 5, II | "… data concerning health or sex life, genetic or biometric data, when linked to a natural person" | Whether a frontal wellness signal is "health" or "biometric" data is not settled by the text. We adopt the conservative reading (treat as sensitive). |
| Pseudonymisation — Art. 13, § 4 | "… a datum loses the possibility of direct or indirect association with an individual, except through the use of additional information kept separately by the controller in a controlled and secure environment." | What `src/privacy.py` does. It is **not** anonymisation. |
| Anonymisation — Art. 5, XI | "use of reasonable technical means available at the time of processing, by which a datum loses the possibility of direct or indirect association with an individual" | Not claimed by this project. Only anonymised data falls outside the law (Art. 12, main clause: "Anonymised data shall not be considered personal data for the purposes of this Law, except when…"). |

**INFERENCE (confidence medium):** EEG recordings have been studied as a biometric trait, so pseudonymised EEG features may allow re-identification; a peer-reviewed reference is still to be added before this sentence goes into the report.

**Correction to the previous version:** it cited "Art. 13 & Art. 5 XI" for pseudonymisation. Art. 5, XI defines *anonymisation*; pseudonymisation is Art. 13, § 4.

---

## 2. Legal basis (Art. 11) — correction

The previous version (and `config.yaml → privacy.legal_basis`) declared **Art. 11, II, c**, plus **Art. 11, II, f**. Both are reviewed below.

| Basis | The text says (English translation) | Fits BrainPause? (our reading) |
|---|---|---|
| Art. 11, I | "when the data subject or their legal guardian consents, in a specific and highlighted manner, for specific purposes;" | **Yes — proposed basis.** The volunteers signed written consent. Must also meet Art. 5, XII ("free, informed, and unambiguous manifestation … for a determined purpose") and Art. 8, § 4 ("… generic authorisations for the processing of personal data shall be null and void."). |
| Art. 11, II, c | "carrying out studies by a research body, ensuring, whenever possible, the anonymisation of sensitive personal data;" | **Weak fit.** "Research body" is defined in Art. 5, XVIII as "a body or entity of direct or indirect public administration or a non-profit private legal entity … that includes basic or applied research in its institutional mission or social/statutory purpose …". The definition is about the **institution**; a seminar run by students is not, by itself, a study by the institution. Using II, c would need Unisinos to act as the research body (open question). |
| Art. 11, II, f | "protection of health, exclusively, in a procedure carried out by health professionals, health services, or a health authority;" | **No — removed.** BrainPause is a wellness prototype, not a health procedure; invoking "health protection" would also contradict the wellness framing (section 7). |
| Art. 4, II, b (academic purposes) | Art. 4: "This Law does not apply to the processing of personal data: … II - carried out exclusively for: … b) academic purposes, with Arts. 7 and 11 of this Law applying to this case;" | Even under the academic exception, Arts. 7 and 11 still apply, so a legal basis is still required. It does not replace consent. |

**Proposed value for the config (owner of `config.yaml` to apply):**
`legal_basis: "LGPD Art. 11, I (specific and highlighted written consent)"`

**Checks the team must do on the signed consent forms (open):**
- [ ] Purpose stated as the academic wellness seminar (specific, not generic — Art. 8, § 4).
- [ ] Data listed: single-channel frontal signal, app indices, task events, self-reported sleep/caffeine.
- [ ] Sharing of pseudonymised data with the team named.
- [ ] Access from Angola stated (section 3).
- [ ] Retention and withdrawal at any time; contact for requests.

---

## 3. International transfer (team member in Angola)

| Item | The text says (English translation) | Our reading |
|---|---|---|
| Art. 33, main clause | "The international transfer of personal data is only permitted in the following cases:" | Remote access from Angola to pseudonymised data is treated as an international transfer. |
| Art. 33, VIII | "when the data subject has provided specific and highlighted consent for the transfer, with prior information on the international nature of the operation, clearly distinguishing it from other purposes;" | Most direct route: a separate, highlighted consent line for access from Angola. |
| Art. 33, I | "to countries or international organisations that provide an adequate level of personal data protection…" | **INFERENCE (confidence medium-low):** we found no ANPD adequacy decision covering Angola; not verified. |

Until the consent line is confirmed, only synthetic data and public-dataset features (COG-BCI) should be accessed from outside Brazil.

---

## 4. LGPD principles (Art. 6) and how the architecture relates

| Principle | Article | Architecture | Limitation (honest status) |
|---|---|---|---|
| Purpose | Art. 6, I | Single stated purpose: per-session vigilance-drop estimate with a pause suggestion. | — |
| Necessity | Art. 6, III ("limitation of processing to the minimum necessary…") | No name, tax ID, phone, address or photo in the pipeline; only band features and model outputs. | Raw signal files of new sessions are personal data; keep them out of the repository. |
| Free access / transparency | Art. 6, IV and VI; Art. 9 | Dashboard and local store allow inspection of what was recorded. | — |
| Security | Art. 6, VII; Art. 46 | FHIR `meta.security` = HL7 v3 Confidentiality `R`; pseudonyms only. | MQTT runs unencrypted on 1883 by default; SQLite is not encrypted. |
| Non-discrimination | Art. 6, IX | No ranking, "brain score" or comparison between people. | — |
| Accountability | Art. 6, X | UTC timestamps; provenance tag on every Observation. | Defect (c) of the audit: the local store overwrote the previous run — resolved via per-run `(run_id, id)` keying in `src/local_store.py`. |

---

## 5. Technical safeguards implemented

### 5.1 Pseudonymisation at ingestion — `src/privacy.py`
- `pseudonymize_identifier()` keeps only allow-listed opaque IDs (`P01`, `user-NN`, `sub-NN`, `anon-<hex>`, UUID); **anything else is replaced** by `anon-<12 hex>`. (Fixed: a bare first name without spaces used to pass through unchanged.)
- Recommended mode: secret key in the environment variable `BRAINPAUSE_PSEUDONYM_KEY` → HMAC-SHA256. Without it, a public legacy salt is used and a warning is logged; with the public salt, anyone holding the repository can test a guessed e-mail or name against a pseudonym.
- The name↔ID table stays outside the repository, with the controller (Art. 13, § 4: "additional information kept separately").
- The FHIR builder pseudonymises `user_id` again (defence in depth).

### 5.2 FHIR labels — `src/fhir_builder.py`
- `meta.security`: `http://terminology.hl7.org/CodeSystem/v3-Confidentiality#R` on every resource.
- `meta.security`: `http://terminology.hl7.org/CodeSystem/v3-ActReason#HTEST` ("test health data") on synthetic data.
- `meta.tag` + `Observation.method`: provenance (`device-live`, `session-replay`, `simulated`).
- `Patient/<pseudonym>` is a technical FHIR subject reference, not a clinical patient record (see `fhir/examples/Patient-P01.json`).

### 5.3 Right to erasure — `src/local_store.py`
- Art. 18, VI: "erasure of personal data processed with the consent of the data subject, except in the cases provided for in Art. 16 of this Law;"
- `delete_subject_data(subject_id)` removes a subject's observations from the edge store. Copies elsewhere (exports, team machines, broker logs) must be deleted by procedure.

### 5.4 Storage limitation — `src/local_store.py`
- Art. 16, main clause: "Personal data shall be deleted after the termination of their processing, within the scope and technical limits of the activities, …"
- `purge_old_published_observations(retention_days)` removes published records after `retention_days` (default 7); unpublished records are kept until sent.
- Proposed project rule: delete identified raw data after the course assessment unless new consent is given.

---

## 6. Ethics committee (CEP/CONEP) — open question, not a conclusion

**Question for the professor:** does recording physiological signals from volunteers and presenting their pseudonymised results in class require review by a Research Ethics Committee?

Points that bear on the answer (no conclusion drawn here):
- CNS Resolution 466/2012 sets the general rules for research involving human beings. The official PDF URL (https://conselho.saude.gov.br/resolucoes/2012/Reso466.pdf) redirected to the CNS home page on 28/11/2026; the text was not re-checked in this round.
- CNS Resolution 510/2016, Art. 1, covers "research in Human and Social Sciences whose methodological procedures involve the use of data directly obtained from participants…". Its sole paragraph says: "The following shall not be registered nor evaluated by the CEP/CONEP system: … VIII – activity carried out exclusively for education, teaching, or training without scientific research purpose, by undergraduate students, technical course students, or specialisation professionals." (Text read from a university mirror, https://www.furb.br/web/upl/arquivos/201702061757160.CNS_5102016.pdf, because the official URL https://conselho.saude.gov.br/resolucoes/2016/Reso510.pdf redirected.)
- Observations, for discussion only: the listed exemption names undergraduate, technical and specialisation students and does not mention master's programmes; 510/2016 is scoped to the human and social sciences; the collection here is of physiological signals; and the seminar's results could later be used in research (a dissertation or article), which is a "scientific research purpose".

---

## 7. Wellness product × medical device

> **DRAFT — to be rewritten by the authors.**

**Brazil — Anvisa RDC No. 657, of 24/03/2022** (Official Gazette No. 61, 30/03/2022), on software as a medical device (SaMD). Art. 1, § 2: "This Resolution does not apply to the following software: I - for wellness;". Art. 2, IX defines them as "Software intended to encourage and maintain wellness, including healthy activities such as physical exercise, or to encourage and maintain health management and a healthy lifestyle that are not intended for prevention, diagnosis, treatment, rehabilitation, or contraception;". Art. 4 points risk classification to RDC No. 185/2001 "or subsequent regulations"; RDC No. 185/2001 was revoked by RDC No. 751/2022 (Art. 66, I; in force on 01/03/2023 per Art. 67), so RDC 751/2022 is the current reference.

**United States — FDA, *General Wellness: Policy for Low Risk Devices*** (guidance issued 06/01/2026; "This document supersedes … issued on September 27, 2019"; docket FDA-2014-N-1039). Examples of wellness claims include "Claims to improve mental acuity, instruction following, concentration" and "Claims to promote relaxation or manage stress;". Products using non-invasive sensing may be general wellness products if, among other conditions, they "are not intended for the diagnosis, cure, mitigation, prevention, or treatment of a disease or condition;" and "do not include claims, functionality, or outputs that prompt or guide specific clinical action or medical management;". A notification that "evaluation by a healthcare professional may be helpful" is allowed if it does "not identify or name a specific disease or medical condition;" and does "not characterize the output as abnormal, pathological, or diagnostic;". FDA guidance documents "do not establish legally enforceable responsibilities"; this is a US reference, used here as a benchmark only.

**Our reading.** On both texts, BrainPause stays in the wellness category only while its intended use and its claims stay there: a focus/pause suggestion for study sessions, with no prevention, diagnosis or treatment purpose. Things that would move it out: indicating it for ADHD or any condition, promising treatment or prevention, calling a result "abnormal", or showing clinical thresholds. Whether a specific claim crosses the line is a question for the team and, if needed, a regulatory professional.

---

## 8. Recommendations before any use beyond the seminar

1. MQTT over TLS (port 8883) with client authentication; no public broker for non-synthetic data.
2. Encryption at rest for `fhir_observations.db` (SQLCipher or OS volume encryption).
3. Consent form v1 for the new sessions, with the checklist of section 2 and the Angola line of section 3.
4. Replace the provisional CodeSystem URL (`https://brainpause.example.org/...`) with a URL the project controls.

---

## Sources (accessed 28/11/2026)

- LGPD, Brazilian Federal Law No. 13.709/2018 (official text): https://www.planalto.gov.br/ccivil_03/_ato2015-2018/2018/lei/l13709.htm
- Anvisa RDC No. 657/2022 (compiled text): https://antigo.anvisa.gov.br/documents/10181/5141677/RDC_657_2022_COMP.pdf/d2da154d-bd76-40ba-87ee-3d9baadb5dd3
- Anvisa RDC No. 751/2022 (compiled text): https://antigo.anvisa.gov.br/documents/10181/5672055/%281%29RDC_751_2022_COMP.pdf/4aef938f-dec2-42b2-8f06-5ec94abfbe31
- FDA, General Wellness: Policy for Low Risk Devices (page): https://www.fda.gov/regulatory-information/search-fda-guidance-documents/general-wellness-policy-low-risk-devices — PDF: https://www.fda.gov/media/90652/download
- CNS Resolution 510/2016 (mirror): https://www.furb.br/web/upl/arquivos/201702061757160.CNS_5102016.pdf
- HL7 v3 ActReason (HTEST): https://terminology.hl7.org/CodeSystem-v3-ActReason.json
