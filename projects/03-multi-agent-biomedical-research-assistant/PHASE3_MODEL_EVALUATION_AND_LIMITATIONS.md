# Model Evaluation and Known Limitations

These are small, informal observations, not a benchmark. Each live result comes
from a single run, and the code changed between runs, so the runs are not directly
comparable. The setup was CPU-only Ollama on an Intel i5-6300U with 16 GB RAM.

## 1. Qwen3.5 4B Synthetic Mock-Evidence Evaluation

### 1.1 Evaluation configuration

| Item | Observed value |
|---|---|
| Model | `qwen3.5:4b-q4_K_M` |
| Ollama endpoint | `/api/chat` |
| Evaluation type | Direct Ollama Chat API |
| Evidence records | 4 synthetic records |
| Prompt | `phase3_mock_evidence_prompt_v3.txt` |
| Runner | `run_phase3_mock_qwen3_5_v3.ps1` |
| Thinking | Disabled (`false`) |
| Context | `12288` |
| Generation limit | `8192` |
| API completion | `Done: True` |
| Completion reason | `stop` |
| Generated tokens | `2317` |
| Evidence headings | `4 / 4` |
| Main sections | `3 / 3` |
| Final marker | `END OF REPORT` present |
| Prohibited non-significance wording check | `False` |
| PMID citation occurrences | `66` |

The runner's automated structural checks passed.

Manual review found that the numerical findings for all four synthetic records were preserved. The report correctly treated the missing statistical-significance result in PMID 99000001 as unknown.

The report also used `Author-reported limitations: Not reported` for all four records.

**Interpretation:** Structural and numerical checks passed for this run. Semantic review was a partial pass because of the two observed findings documented below.

Citation count is only a coverage indicator. It does not independently establish that every cited statement is semantically supported.

### 1.2 Observed Qwen3.5 semantic limitations

#### Limitation 1 — Observational cohort described with assignment language

**Evidence record:** PMID 99000002, a prospective observational cohort study.

**Observed output:**

In the Cross-Study Synthesis, the report said the study "assigned" 150 participants to the high-physical-activity group and 150 participants to the low-physical-activity group.

**Why this is inaccurate:**

The supplied abstract reports an observational cohort and compares participants by physical-activity level. It does not report random assignment or intervention allocation.

The word "assigned" can imply experimental allocation that is not supported by the evidence record.

**Preferred description:**

"The cohort included 150 participants with high physical activity and 150 participants with low physical activity," or equivalent neutral grouping language.

**Classification:** Observed model limitation — study-design language and observational-versus-interventional distinction.

#### Limitation 2 — Demographic characteristic categorized as a cardiovascular outcome

**Evidence record:** PMID 99000003, a case-control study comparing adults with type 2 diabetes with heart failure against adults with type 2 diabetes without heart failure.

**Observed output:**

Under "Reported cardiovascular outcome or measure," the report listed "Mean age."

**Why this is inaccurate:**

Mean age is a demographic characteristic, not a cardiovascular outcome or cardiovascular measure.

The supplied abstract says no additional cardiovascular outcome was reported. Heart-failure status defines the case and comparison groups.

**Preferred description:**

Record mean age under numerical and demographic findings. State separately that heart-failure status defines the selected groups and that no additional cardiovascular outcome was reported.

**Classification:** Observed model limitation — evidence-field classification and outcome taxonomy.

### 1.3 What passed and what did not

**Passed in this synthetic run:**

- All four supplied PMIDs were represented once in the evidence-by-evidence audit.
- The report contained the three required main sections and the exact completion marker.
- Numerical group sizes, denominators, follow-up durations, event counts, ages, and blood-pressure values matched the supplied records.
- The report did not infer statistical non-significance from the absence of a significance result.
- The case-control sample was described as selected study groups, not population prevalence.
- Author-reported limitations were marked as not reported rather than inferred from missing outcome fields.

**Not passed in this synthetic run:**

- The observational cohort was described using the potentially misleading verb "assigned."
- Mean age was placed under the cardiovascular outcome or measure field.

These are observed limitations of the tested Qwen3.5 run. They are not claims that every future run will repeat the same behaviour.

No further prompt version is planned as part of this synthetic evaluation.

The prompt and runner of this synthetic test are not part of this project folder.

---

## 2. Live-run history

| Date | Model | Result |
|---|---|---|
| 2026-12-11 | `qwen2.5:3b` | Planning, Retrieval and Analysis completed (524 s) |
| 2026-12-12 | `qwen3.5:4b` | Validation failed: all 16 returned claims were reworded, some reversed (2230 s) |
| 2026-12-13 | `qwen3.5:4b` | Analysis completed; run rejected because of an unrecognised PMID format (since fixed) |
| 2026-12-13 | `qwen3.5:4b` | Resumed: Validation and Summarization completed in about 1 hour; 59 claims, 36 supported, 7 not verified |
| 2026-12-13 | `qwen2.5:3b` | Planning rejected: phrase not in the question (58 s; fallback added) |
| 2026-12-14 | `qwen2.5:3b` | Analysis invented 2 PMIDs, gave a wrong percentage and reversed a finding (702 s) |
| 2026-12-14 | `qwen3.5:2b` | Queries returned nothing; model invented 5 studies; run failed (209 s; guards added) |
| 2026-12-14 | `qwen3.5:2b-q4_K_M` | End-to-end workflow completed; five agents completed and four abstracts retrieved (1830.89 s); research answer still had errors described below |

Errors seen in the completed `qwen3.5:4b` validation include a study background treated as a limitation, a wrong statement marked supported, and a claim marked unsupported although its quote was in the abstract.

---

## 3. Completed live run: `qwen3.5:2b-q4_K_M`

- **Run ID:** `20261214_230404`
- **Status:** Completed
- **Run record:** `artifacts/live_runs/run_20261214_230404_233435.json`
- **Elapsed time:** 1830.89 seconds
- **Retrieved abstracts:** 4
**Workflow agents:** Query Planning, Retrieval, Evidence Analysis, Validation, and Summarization — all completed

This confirms that one complete live execution succeeded. It does not establish the accuracy or reliability of the generated research answer.

The run record's validator reported 28 supported and 27 unsupported claims among 55 claim checks. Its metadata also reported `unverified_count: 2`. These are validator outcomes, not human-labelled accuracy measurements; do not treat them as proof that the supported claims are true or that unsupported claims are false.

### 3.1 Issues found when comparing the output with abstracts saved in the run record

#### PMID 43163599 — supported numerical results were not verified

The retrieved abstract reports heart-failure hospitalization incidence rates of 19.7 versus 25.5 per 1,000 person-years (HR 0.80, 95% CI 0.66–0.96). It also reports all-cause mortality incidence rates of 20.5 versus 19.5 per 1,000 person-years (HR 0.99, 95% CI 0.81–1.21).

The generated answer's validation exclusions marked these numerical results as not verified, despite their presence in the abstract. This is an observed validator false negative.

#### PMID 42430222 — comparison groups and outcomes were misattributed

The abstract compares each working-hours group with participants working 1–34 hours per week:

- 35–40 hours: OR 0.524 for coronary heart disease and OR 0.411 for angina.
- 41–54 hours: OR 0.125 for angina.
- 55 or more hours: OR 1.496 for hypertension.

The generated evidence audit misassigned the comparison group and paired some odds ratios with the wrong outcome. Because this is a cross-sectional study, associations should not be presented as proof that working hours cause or prevent an outcome.

#### Cross-study synthesis — study count and design were misstated

The run retrieved four abstracts, but the synthesis said "All three studies." It also described the target-trial emulation in PMID 43163599 as an interventional study. The abstract describes an observational target-trial emulation, not a randomized intervention.

These errors show that a source citation or a validator verdict is not a substitute for checking study design, population, outcome, and comparator in the abstract.

This review compared the output with the abstracts stored in the run record. It was not a systematic review of the full articles.

---

## 4. Short model comparison (2026-12-14)

Three short questions about a given text:

| | `qwen3.5:2b-q4_K_M` | `qwen2.5:3b` |
|---|---|---|
| Correct answers | 3 of 3 | 3 of 3 |
| Extra errors | Invented `p<0.05` | None seen |
| Generation speed | 12.2 tokens/s | 8.6 tokens/s |
| Prompt speed | 44 tokens/s | 24 tokens/s |

`qwen3.5:2b-q4_K_M` was chosen for speed. This test does not show that it is more accurate; `qwen2.5:3b` made no extra error in it.

---

## 5. What remains

- Measure validator accuracy against claims labelled by human reviewers.
- Test whether findings and validator errors repeat across multiple live runs.
- Review generated evidence against full articles when full-text access is available; this workflow currently reads abstracts only.
- Do not use the generated answer as clinical advice or as a substitute for qualified human review.
