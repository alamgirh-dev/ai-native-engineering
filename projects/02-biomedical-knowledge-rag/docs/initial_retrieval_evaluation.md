
# Initial Retrieval Evaluation Report

**Project:** Biomedical Knowledge RAG\
**Evaluation date:** December 4, 2026\
**Evaluation status:** Initial / Exploratory

## 1. Evaluation Objective

Evaluate the existing BM25 + vector hybrid retrieval pipeline using a fixed local PubMed corpus and manually reviewed relevance judgments.

The evaluation uses the existing retrieval implementation and metrics. It does not introduce a new retrieval architecture.

## 2. Evaluation Setup

| Component | Configuration |
|---|---|
| Source | Local PubMed corpus |
| Corpus documents | 100 |
| Generated chunks | 236 |
| Embedding model | nomic-embed-text:v1.5 |
| Lexical retrieval | BM25 |
| Vector retrieval | Embedding similarity |
| Hybrid fusion | Reciprocal Rank Fusion (RRF) |
| Candidate K | 50 |
| Retrieval K | 50 |
| Manually reviewed unique documents | Top 5 per query |
| Evaluation queries | 4 |

## 3. Evaluation Queries

| Query ID | Evaluation question | Known relevant PMID |
|---|---|---|
| Q1 | How can laboratory test measurements from different medical centers be harmonized when reference intervals differ? | 43102113 |
| Q2 | How can FHIR and OMOP be integrated to improve interoperability and reuse of electronic health record data? | 43038538 |
| Q3 | How can synthetic longitudinal EHR trajectories be generated and evaluated for critically ill patients? | 43056264 |
| Q4 | Can preconception electronic health record data predict perinatal depression and acute psychiatric care? | 43009270 |

## 4. Relevance Judgment Scale

- **2 — Directly relevant:** The document directly addresses the information need.
- **1 — Partially relevant:** The document addresses a related topic but differs in population, scope, or specific information need.
- **0 — Not relevant:** The document does not meaningfully answer the query.

Judgments were assigned through manual inspection of the retrieved abstracts.

## 5. Retrieved Document Rankings

### Q1 — Laboratory Data Harmonization

| Rank | PMID | Relevance |
|---:|---|---:|
| 1 | 43102113 | 2 |
| 2 | 43061281 | 0 |
| 3 | 43056264 | 0 |
| 4 | 43085651 | 0 |
| 5 | 43070455 | 0 |

### Q2 — FHIR and OMOP Interoperability

| Rank | PMID | Relevance |
|---:|---|---:|
| 1 | 43038538 | 2 |
| 2 | 43061281 | 0 |
| 3 | 43070455 | 0 |
| 4 | 43107135 | 0 |
| 5 | 43011290 | 0 |

### Q3 — Synthetic Longitudinal EHR Trajectories

| Rank | PMID | Relevance |
|---:|---|---:|
| 1 | 43056264 | 2 |
| 2 | 43064096 | 1 |
| 3 | 43085651 | 0 |
| 4 | 43049975 | 1 |
| 5 | 43108486 | 0 |

### Q4 — Perinatal Mental Health Prediction

| Rank | PMID | Relevance |
|---:|---|---:|
| 1 | 43009270 | 2 |
| 2 | 43066084 | 1 |
| 3 | 43068293 | 0 |
| 4 | 43038538 | 0 |
| 5 | 43085651 | 0 |

## 6. Retrieval Metrics

Metrics were calculated using the manually assigned relevance grades.

| Metric | Result |
|---|---:|
| Mean Precision@5 | 0.35 |
| Mean Reciprocal Rank (MRR) | 1.0000 |
| Mean graded nDCG@5 | 0.9958 |
| Recall@5 | Not reported |

Recall is not reported because relevance judgments cover only the retrieved top-five documents, not the complete corpus.

## 7. Observations

1. All four known target documents appeared at Rank 1.
2. Q1 and Q2 returned their directly relevant document first, followed by documents that were not relevant to the specific information need.
3. Q3 retrieved related synthetic trajectory research in addition to the directly relevant EHR study.
4. Q4 retrieved a related EHR mental-health study from a different population.
5. The current experiment evaluates the combined BM25 + vector hybrid retrieval pipeline. It does not establish whether hybrid retrieval outperforms BM25 or vector retrieval independently.

## 8. Evaluation Limitations

- The evaluation contains only four queries.
- Queries were constructed around known documents in the existing corpus. This makes the experiment a preliminary known-document retrieval test rather than an independent benchmark.
- Only the top five unique documents per query were manually reviewed.
- The corpus contains broad biomedical literature rather than a dedicated corpus for each evaluation topic.
- Relevance judgments are preliminary and based on abstracts, not full-text expert review.
- Corpus-wide recall cannot be established from the available judgments.
- Results should not be interpreted as evidence of general retrieval performance across biomedical questions.

## 9. LLM Answer Generation: Model and Observed Limitations

### 9.1 Model Configuration

| Component | Configuration |
|---|---|
| Model | qwen2.5:3b |
| Runtime | Local Ollama |
| Generation approach | Prompt-based generation |
| Fine-tuning | Not performed |
| Citation validation | PMID format and allowed-source validation |

The model is used to generate biomedical answers from retrieved evidence. It is not treated as an independent source of biomedical knowledge.

### 9.2 Answer Quality Evaluation

Three representative scenarios were evaluated:

| Scenario | Final observed behavior |
|---|---|
| Direct subgroup comparison | Identified the comparison, reported 2.9% vs 7.1%, HR 0.35, 95% CI 0.17–0.73, and p=0.005. Preserved the Alzheimer's disease and atrial fibrillation subgroup and distinguished association from causation. |
| Broad population generalization | Recognized that subgroup-specific evidence was insufficient to establish a conclusion for all elderly patients with atrial fibrillation. |
| Insufficient evidence for myocardial infarction | Abstained from making a treatment-effect conclusion. The first attempt omitted citations; the retry supplied permitted PMID citations and passed citation validation. |

These results indicate that the model can perform the tested evidence-synthesis tasks under the current prompt and evidence conditions. They do not establish general biomedical reliability.

### 9.3 Observed Model Limitations

The following limitations were observed during iterative answer-generation evaluation:

1. **Citation-format inconsistency:** The model did not consistently follow the required citation format. Some responses omitted citations, while earlier responses combined multiple PMIDs inside one citation bracket.

2. **Citation placement:** Citations were sometimes placed in a separate supporting-evidence section rather than directly alongside the factual claims they support.

3. **Numerical evidence omission:** During earlier evaluation attempts, the model sometimes omitted available numerical results, including comparative outcome values and effect estimates. The latest direct-comparison evaluation reported these values correctly.

4. **Population generalization and causal wording:** Earlier responses sometimes extended subgroup-specific findings to broader populations or used wording that could imply a causal treatment effect. The latest evaluated response avoided these errors, but the limited test set does not establish that the problem has been eliminated.

5. **Dependence on prompt and retry behavior:** In the myocardial infarction scenario, the first generation attempt omitted citations. A subsequent retry produced a citation-compliant answer. This demonstrates that retry-based correction can help, but does not guarantee correct behavior in every case.

### 9.4 Citation Validation Limitations

The current citation validator checks whether:

- The answer is non-empty.
- At least one PMID citation is present.
- Cited PMIDs belong to the retrieved evidence set.

It does not establish whether:

- Each factual claim is actually supported by its associated source.
- A cited paper entails the clinical conclusion.
- Numerical values in the answer match the original publication.
- The answer is clinically correct or free from unsupported reasoning.

Therefore, passing citation validation must not be interpreted as proof of factual or clinical correctness.

### 9.5 Evaluation Limitations

- Only three representative answer-generation scenarios were evaluated.
- The scenarios use the evidence summaries supplied by the benchmark script, not a comprehensive full-text clinical evidence dataset.
- The results are based on a limited number of test cases and do not establish performance across different biomedical specialties or question types.
- No expert clinical adjudication was performed.
- Prompt iterations improved the observed outputs, but they do not remove the model's underlying limitations.

The model's observed limitations are documented as engineering and evaluation constraints. The results should not be interpreted as proof that every error is inherent to the model.

## 10. Conclusion

The initial experiment successfully retrieved the known target document at Rank 1 for all four evaluation queries.

The preliminary results demonstrate that the existing hybrid retrieval pipeline can retrieve the selected known documents from the local PubMed corpus.

However, the small query set, known-document query construction, and incomplete relevance judgments limit the conclusions that can be drawn.

This report represents an initial retrieval evaluation baseline for the Biomedical Knowledge RAG project, not a comprehensive retrieval-quality benchmark.
