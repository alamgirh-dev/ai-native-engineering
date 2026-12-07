# Biomedical RAG — Retrieval Evaluation Report

## 1. Evaluation Summary

**Evaluation date:** 6 December 2026\
**Project:** Biomedical Knowledge RAG\
**Evaluation phase:** Phase 2 — Advanced RAG & Biomedical RAG\
**Status:** Initial retrieval baseline completed

This evaluation measures the retrieval quality of the current hybrid retrieval and reranking pipeline against a manually judged biomedical query-document dataset.

The benchmark completed successfully across all six evaluation queries.

## 2. Evaluation Dataset

The relevance judgment dataset is:

`data/evaluation/relevance_judgment_pool_v2.csv`

| Dataset property | Value |
|---|---:|
| Evaluation queries | 6 |
| Query-document judgment pairs | 145 |
| Fully judged pairs | 145 |
| Unjudged pairs | 0 |

### Query coverage

| Query ID | Judged pairs |
|---|---:|
| ehr-interoperability | 28 |
| lab-harmonization | 24 |
| synthetic-ehr | 22 |
| llm-reproducibility | 24 |
| ai-causation | 20 |
| non-animal-models | 27 |
| **Total** | **145** |

### Relevance grade distribution

| Grade | Meaning | Count |
|---:|---|---:|
| 0 | Irrelevant | 123 |
| 1 | Partially relevant | 12 |
| 2 | Highly relevant | 10 |
| | **Total** | **145** |

Relevance is assigned to each query-document pair. The same document may receive different relevance grades for different queries because relevance depends on the information need expressed by the query.

## 3. Retrieval Pipeline

The benchmark evaluates the current live retrieval pipeline:

1. Load the local PubMed corpus.
2. Generate biomedical chunks.
3. Generate document embeddings.
4. Retrieve candidates using BM25 and vector search.
5. Combine retrieval results through hybrid retrieval.
6. Rerank candidates using Qwen3-Reranker-0.6B through the llama.cpp reranking endpoint.
7. Deduplicate results by `document_id`.
8. Compare the ranked documents with the manually judged relevance dataset.

### Retrieval configuration

| Parameter | Value |
|---|---:|
| Hybrid candidate retrieval | 20 |
| Final reranked results | 20 |
| Evaluation cutoff | 5 |
| Evaluation queries | 6 |

The evaluation uses unique `document_id` values for matching rankings with relevance judgments. PMID/source IDs are retained for evidence identification, not metric matching.

## 4. Evaluation Metrics

The benchmark reports macro-average metrics across the six queries.

### Precision@5

Measures the proportion of relevant documents among the top five retrieved documents.

A document is considered relevant for this metric when its relevance grade is greater than zero.

### Recall@5

Measures the proportion of all judged relevant documents for a query that appear in its top five results.

The denominator is the number of relevant documents in that query's judged candidate pool.

### Mean Reciprocal Rank (MRR)

Measures the reciprocal rank of the first relevant result for each query, averaged across all queries.

The current evaluation uses rankings returned up to depth 20.

### Graded nDCG@5

Measures ranking quality while accounting for different relevance grades and the positions at which documents appear.

The gain function is:

`gain(relevance) = 2^relevance - 1`

Therefore, highly relevant documents contribute more gain than partially relevant documents.

## 5. Baseline Results

<details>
<summary>Aggregated retrieval metrics</summary>

| Metric | Baseline result |
|---|---:|
| Precision@5 | **0.4333** |
| Recall@5 | **0.6964** |
| MRR (depth 20) | **1.0000** |
| Graded nDCG@5 | **0.8049** |

</details>

### Interpretation

**Precision@5 — 0.4333**

Approximately 43.33% of the top-five results are relevant on average. This corresponds to approximately 2.17 relevant results per query in the top five.

This indicates room for improving the proportion of useful documents in the highest-ranked results.

**Recall@5 — 0.6964**

The system retrieves approximately 69.64% of the judged relevant documents in the top five results on average.

This is a useful initial result, although some relevant documents remain outside the top-five positions.

**MRR — 1.0000**

Every evaluation query has a relevant document at rank one.

This is a strong signal that the current pipeline consistently places at least one relevant document at the top of the ranking.

**Graded nDCG@5 — 0.8049**

The system demonstrates good initial ranking quality when both relevance grades and ranking positions are considered.

However, the result does not mean that every highly relevant document appears near the top. Query-level results are needed to identify individual weaknesses.

## 6. Limitations

The following limitations must be considered when interpreting this baseline:

1. **Limited query coverage:** The benchmark contains six queries. It is not sufficient to establish general performance across all biomedical information needs.

2. **Judged-pool recall:** Recall@5 is calculated against relevant documents in the manually judged candidate pool. It does not represent absolute recall over the entire PubMed corpus.

3. **Limited corpus coverage:** The benchmark uses the current local PubMed corpus, not the full PubMed collection.

4. **Macro-average reporting:** Each query contributes equally to the aggregate metrics, regardless of how many relevant documents it contains.

5. **No statistical confidence interval:** The current report does not include confidence intervals or significance testing.

6. **No query-level metric breakdown:** The current benchmark output reports aggregate metrics. Individual query performance should be recorded in a future evaluation improvement.

7. **No clinical validation:** Retrieval performance does not establish clinical accuracy, safety, or suitability for diagnosis or treatment decisions.

## 7. Baseline Conclusion

The current Biomedical RAG retrieval pipeline establishes the following initial baseline:

- It retrieves a relevant document at rank one for all six benchmark queries.
- Its graded top-five ranking quality is promising, with nDCG@5 of 0.8049.
- Precision@5 of 0.4333 indicates an opportunity to improve top-five result relevance.
- Recall@5 of 0.6964 indicates that some judged relevant documents are still missed in the top five.

These metrics provide a reproducible comparison point for future retrieval improvements.

No retrieval component should be considered improved solely because one metric increases. Future comparisons should examine all metrics together and preserve the same evaluation queries and relevance judgments.

## 8. Reproducibility

Run the benchmark from the project root:

```powershell
python scripts/evaluate_retrieval.py
```

The script loads the current PubMed corpus and relevance judgment CSV, executes live retrieval and reranking, and calculates the aggregate metrics.

The evaluation dataset and its relevance grades should remain unchanged when comparing retrieval configurations. Any intentional dataset revision should be documented separately.

**Current baseline:**

| Metric | Value |
|---|---:|
| Precision@5 | 0.4333 |
| Recall@5 | 0.6964 |
| MRR | 1.0000 |
| Graded nDCG@5 | 0.8049 |

**Status:** Initial retrieval evaluation baseline documented.