# Biomedical Knowledge RAG

A project-first implementation of a biomedical Retrieval-Augmented Generation (RAG) system using PubMed literature, hybrid retrieval, neural reranking, and locally hosted language models.

This project explores how to retrieve biomedical evidence, select relevant context, generate evidence-grounded answers, validate source citations, and abstain when the available evidence is insufficient.

It is part of the 90-Day AI-Native Software Engineering Roadmap.

## 1. Project Goals

The objective is to build a practical Biomedical RAG application that can:

- Ingest and parse biomedical articles from PubMed.
- Clean and structure biomedical documents with source metadata.
- Split documents into biomedical-aware chunks.
- Generate local document and query embeddings.
- Retrieve evidence using BM25 and vector similarity.
- Combine retrieval results using hybrid search.
- Rerank candidate evidence using a local reranker.
- Select relevant context for answer generation.
- Generate answers grounded in retrieved evidence.
- Attach PMID citations to factual statements.
- Reject missing, malformed, incorrectly positioned, or unsupported citations.
- Abstain when no usable evidence is available or when the supplied evidence is insufficient.
- Evaluate retrieval quality using manually reviewed relevance judgments.

## 2. Architecture Overview

### Query-time RAG workflow

The interactive question-answering script searches PubMed for each question rather than querying only the previously saved local corpus.

```mermaid
flowchart TD
    A[User Question] --> B[Query Rewriting]
    B --> C[PubMed Search]
    C --> D[Fetch Article XML]
    D --> E[Parse Biomedical Documents]
    E --> F[Biomedical Chunking]
    F --> G[Local Embeddings]
    F --> H[BM25 Retrieval]
    G --> I[Vector Retrieval]
    H --> J[Hybrid Retrieval]
    I --> J
    J --> K[Qwen3 Reranking]
    K --> L[Context Selection]
    L --> M[Qwen2.5 Answer Generation]
    M --> N[Citation Validation]
    N --> O[Validated Answer]
    N --> P[Retry if Validation Fails]
    P --> M
```

### Corpus ingestion workflow

```mermaid
flowchart TD
    A[PubMed Search Query] --> B[PubMed E-utilities]
    B --> C[Article XML Retrieval]
    C --> D[XML Parsing]
    D --> E[Biomedical Document Schema]
    E --> F[Processed Corpus]
    F --> G[data/processed/pubmed_corpus.json]
```

### Retrieval evaluation workflow

```mermaid
flowchart TD
    A[Local PubMed Corpus] --> B[Biomedical Chunking]
    B --> C[Embeddings]
    B --> D[BM25 Index]
    C --> E[Hybrid Retrieval]
    D --> E
    E --> F[Reranking]
    F --> G[Unique Document Ranking]
    G --> H[Manual Relevance Judgments]
    H --> I[Retrieval Metrics]
```

The current implementation uses an in-memory BM25 and vector retrieval workflow. It does not require a persistent vector database.

## 3. Technology Stack

| Component | Technology |
|---|---|
| Language | Python 3.13 |
| Data validation | Pydantic |
| HTTP client | HTTPX |
| Biomedical source | PubMed |
| Document format | PubMed XML |
| Chunking | Custom biomedical chunking |
| Embeddings | nomic-embed-text:v1.5 |
| Embedding runtime | Ollama |
| Embedding dimension | 768 |
| Lexical retrieval | BM25 |
| Vector retrieval | Embedding similarity |
| Hybrid retrieval | Reciprocal Rank Fusion (RRF) |
| Reranker | Qwen3-Reranker-0.6B-GGUF |
| Reranker runtime | llama.cpp server |
| Answer generation | Qwen2.5:3b |
| Generation runtime | Ollama |
| Evaluation | Custom retrieval metrics |
| Testing | Pytest |
| Code quality | Ruff |

### Local model configuration

**Embedding model**

`nomic-embed-text:v1.5`

**Answer generation model**

`qwen2.5:3b`

**Reranking model**

`Voodisss/Qwen3-Reranker-0.6B-GGUF-llama_cpp:Q4_K_M`

The reranker is served locally through the llama.cpp reranking endpoint.

The application manages the reranker server lifecycle: it checks whether the server is already available, starts it when necessary, waits for readiness, and stops only the process it started.

## 4. Prerequisites

The following environment is used by this project:

- Windows development environment.
- Python 3.13.x.
- Git.
- Ollama installed and accessible locally.
- Required Ollama models downloaded.
- A compatible llama.cpp `llama-server.exe` build with Vulkan support.
- Network connectivity for PubMed requests and initial model downloads.

The project requires Python `>=3.13,<3.14`, as declared in `pyproject.toml`.

### Verify Python

```powershell
python --version
```

### Install project dependencies

Run from this project directory:

```powershell
python -m pip install -e ".[dev]"
```

### Prepare Ollama models

Ensure Ollama is running and accessible at:

`http://localhost:11434`

Pull the required models:

```powershell
ollama pull nomic-embed-text:v1.5
ollama pull qwen2.5:3b
```

Verify the installed models:

```powershell
ollama list
```

### Prepare llama.cpp reranker server

Install a compatible llama.cpp build that provides `llama-server.exe` with Vulkan support.

Verify that it is accessible:

```powershell
Get-Command llama-server
```

If it is not available on PATH, configure the executable explicitly:

```powershell
$env:LLAMA_SERVER_EXECUTABLE = "C:\path\to\llama-server.exe"
```

The application-managed server uses these defaults:

| Setting | Value |
|---|---|
| Host | 127.0.0.1 |
| Port | 9931 |
| Context size | 8192 |
| GPU device | Vulkan0 |
| GPU layers | 99 |
| Reranker model | Qwen3-Reranker-0.6B GGUF |

The model is configured through the Hugging Face repository identifier in the application. Its first startup may require downloading the model.

The server configuration assumes a compatible Vulkan device. Adjusting GPU settings for another environment requires changing the corresponding server configuration.

## 5. Project Structure

```text
02-biomedical-knowledge-rag/
│
├── data/
│   ├── processed/
│   │   └── pubmed_corpus.json
│   └── evaluation/
│       └── relevance_judgment_pool_v2.csv
│
├── docs/
│   ├── initial_retrieval_evaluation.md
│   └── retrieval-evaluation-report.md
│
├── scripts/
│   ├── ask_biomedical_question.py
│   ├── build_evaluation_candidates.py
│   ├── evaluate_answer_quality.py
│   ├── evaluate_retrieval.py
│   └── ingest_corpus.py
│
├── src/
│   └── biomedical_rag/
│       ├── chunking/
│       ├── embeddings/
│       ├── ingestion/
│       ├── parsing/
│       ├── retrieval/
│       ├── schemas/
│       ├── citation_validation.py
│       ├── evaluation.py
│       └── generation.py
│
├── tests/
│   ├── integration/
│   └── unit/
│
└── pyproject.toml
```

The evaluation CSV is an input required by the current retrieval benchmark script. Keep the reviewed dataset at the expected path and preserve its query-document relevance judgments when comparing retrieval configurations.

## 6. Running the Application

Run commands from the project root with the project virtual environment active.

### 6.1 Ingest a local PubMed corpus

```powershell
python scripts/ingest_corpus.py
```

The script searches PubMed using:

`biomedical research[Title/Abstract] AND hasabstract`

The processed corpus is saved to:

`data/processed/pubmed_corpus.json`

### 6.2 Ask a biomedical question

```powershell
python scripts/ask_biomedical_question.py "How can heterogeneous laboratory test results and reference intervals be harmonized across medical centers?"
```

Optional parameters:

```powershell
python scripts/ask_biomedical_question.py "Your biomedical question" --max-documents 30 --top-k 5
```

| Argument | Default | Description |
|---|---:|---|
| `--max-documents` | 30 | Maximum PubMed articles to fetch |
| `--top-k` | 5 | Number of reranked retrieval results |

The workflow:

1. Rewrites the question into a PubMed Boolean query.
2. Searches PubMed and fetches matching article XML.
3. Parses the articles into biomedical documents.
4. Generates biomedical chunks and embeddings.
5. Runs BM25 and vector hybrid retrieval.
6. Reranks the retrieved evidence.
7. Selects context for answer generation.
8. Generates an answer using Qwen2.5:3b.
9. Validates citations against the retrieved evidence.

The reranker server is managed automatically by the application.

### 6.3 Evaluate retrieval quality

```powershell
python scripts/evaluate_retrieval.py
```

This script:

- Loads the local PubMed corpus.
- Generates biomedical chunks and embeddings.
- Executes BM25 and vector hybrid retrieval.
- Reranks the retrieved documents.
- Loads manually reviewed relevance judgments.
- Calculates aggregate retrieval metrics.

The script expects:

`data/evaluation/relevance_judgment_pool_v2.csv`

### 6.4 Evaluate answer quality

```powershell
python scripts/evaluate_answer_quality.py
```

This script runs three representative answer-generation scenarios:

1. Direct subgroup comparison.
2. Population-level generalization.
3. Insufficient evidence for myocardial infarction.

The expected behaviors are reviewed manually. This is a small qualitative evaluation, not a comprehensive automated clinical answer-quality benchmark.

## 7. Retrieval Evaluation

The current expanded retrieval benchmark uses six biomedical queries and 145 manually reviewed query-document pairs.

### Relevance grades

| Grade | Meaning |
|---:|---|
| 0 | Irrelevant |
| 1 | Partially relevant |
| 2 | Highly relevant |

### Current baseline

**Evaluation date:** December 6, 2026

| Metric | Result |
|---|---:|
| Precision@5 | 0.4333 |
| Recall@5 | 0.6964 |
| MRR (retrieval depth 20) | 1.0000 |
| Graded nDCG@5 | 0.8049 |

### Dataset summary

| Property | Value |
|---|---:|
| Evaluation queries | 6 |
| Judged query-document pairs | 145 |
| Grade 0 | 123 |
| Grade 1 | 12 |
| Grade 2 | 10 |
| Unjudged pairs | 0 |

### Interpretation

- MRR of 1.0000 indicates that the first retrieved document was relevant for each of the six benchmark queries.
- Precision@5 of 0.4333 indicates that there is room to improve the relevance of the top-five results.
- Recall@5 of 0.6964 represents recall against the manually judged candidate pool.
- Graded nDCG@5 of 0.8049 indicates promising initial ranking quality when relevance grades and result positions are considered.

These results are an initial benchmark, not proof of general biomedical retrieval performance.

Recall is limited to the manually judged candidate pool and must not be interpreted as corpus-wide PubMed recall.

Detailed reports:

- `docs/retrieval-evaluation-report.md`
- `docs/initial_retrieval_evaluation.md`

The two reports use different evaluation datasets and protocols. Their metric values should not be compared directly.

## 8. Answer Generation, Citations, and Abstention

The generation component uses retrieved evidence as its context and instructs the model not to invent biomedical findings or statistics.

The prompt includes safeguards for:

- Distinguishing direct comparative evidence from descriptive findings.
- Preserving the original study population and subgroup.
- Distinguishing observational association from causal effects.
- Avoiding unsupported numerical claims.
- Avoiding conclusions that go beyond the supplied evidence.
- Abstaining when the supplied evidence is insufficient.

### Context selection

The default generation configuration:

| Setting | Default |
|---|---:|
| Maximum context chunks | 5 |
| Maximum chunks per source document | 2 |
| Maximum characters per chunk | 2500 |

Duplicate chunks are removed before context construction.

### Citation validation

The citation validator checks:

- That an answer is non-empty.
- That at least one PMID citation is present.
- That each citation bracket contains exactly one PMID.
- That citations follow sentence-ending punctuation.
- That every cited PMID belongs to the retrieved evidence.

When citation validation fails, the generation component can retry once using the same evidence and stricter formatting instructions.

Citation validation verifies citation format and source membership. It does not prove that a cited paper actually supports every associated factual claim.

### Abstention behavior

When no usable chunks are available, the application returns a deterministic insufficient-evidence response.

When retrieved documents exist but do not support the requested conclusion, the model is instructed to state that the evidence is insufficient.

This behavior is prompt-guided; it is not a calibrated confidence-threshold system.

## 9. Testing

Run the unit tests:

```powershell
pytest tests/unit
```

Run the integration tests:

```powershell
pytest tests/integration
```

Run both:

```powershell
pytest tests
```

Run Ruff:

```powershell
ruff check .
```

Check formatting:

```powershell
ruff format --check .
```

### Latest verified test results

**Verification date:** December 6, 2026

| Test group | Result |
|---|---:|
| Unit tests | 232 passed |
| Integration tests | 3 passed |
| Total | 235 passed |

The PubMed integration tests use mocked HTTP responses. They verify request construction, XML parsing, metadata extraction, and error propagation; they do not establish live PubMed connectivity.

## 10. Limitations and Safety

This project is an engineering and research demonstration. It is not a clinical decision-support system and must not be used as a substitute for professional medical judgment.

Important limitations:

- The local corpus is limited and is not the complete PubMed collection.
- Retrieval metrics use a small set of six queries.
- Retrieval relevance judgments are manually assigned using the available document evidence.
- Recall@5 is measured against the judged candidate pool, not the entire corpus.
- Answer-quality scenarios are limited and require manual review.
- Citation membership does not guarantee claim-level factual support.
- Prompt-based abstention does not guarantee that every unsupported question will be handled correctly.
- Model outputs may contain errors even when citations pass validation.

Only public or otherwise approved biomedical documents should be used in this project. Do not use identifiable patient records or confidential clinical data in the current development workflow.

The application does not provide individualized diagnosis or treatment instructions.

## 11. Current Project Status

The project has implemented:

- PubMed ingestion and XML parsing.
- Biomedical document schemas and chunking.
- Local embeddings and vector similarity retrieval.
- BM25 and hybrid retrieval.
- Query rewriting.
- Neural reranking with a local llama.cpp server.
- Evidence context selection.
- Qwen2.5-based answer generation.
- Citation membership, format, and placement validation.
- Prompt-guided abstention.
- Retrieval evaluation with manually reviewed relevance judgments.
- Representative answer-generation evaluation.

The current retrieval baseline is documented, and the unit and mocked integration test suites have passed.

Live PubMed connectivity and single-article ingestion have been verified. Final end-to-end RAG workflow verification remains.

## 12. Roadmap Context

This project represents **Phase 2 — Advanced RAG & Biomedical RAG** of the 90-Day AI-Native Software Engineering Roadmap.

The next phase is Multi-Agent RAG, but it will begin only after the current Biomedical RAG deliverable passes its final acceptance review.

---

*Built through project-first learning, practical experimentation, evaluation, and evidence-driven engineering.*


## Phase 2 — Final Completion Report

**Status: Completed with a documented model limitation**

### Implementation

- PubMed document ingestion and parsing
- Text normalization and metadata extraction
- Document chunking and embeddings
- Vector retrieval and BM25
- Hybrid retrieval with Reciprocal Rank Fusion
- Metadata filtering and query rewriting
- Qwen3 reranking through a local llama.cpp server
- Evidence-grounded biomedical answer generation
- PMID citation validation
- Unsupported citation rejection
- Insufficient-evidence abstention
- Retrieval evaluation and answer-quality benchmarking

### Model Configuration

| Component | Model |
|---|---|
| Phase 2 answer-quality benchmark | `qwen3.5:4b-q4_K_M` |
| General application default | `qwen2.5:3b` |
| Query rewriting | Existing project configuration |
| Reranking | Qwen3 Reranker 0.6B GGUF via llama.cpp |
| Embeddings | `nomic-embed-text:v1.5` |

Qwen2.5 remains installed and available for other application workflows. Only the Phase 2 answer-quality benchmark uses Qwen3.5.

Citation punctuation normalization is enabled specifically for the Phase 2 benchmark. The shared generation default and strict citation validation rules remain unchanged.

### Automated Verification

| Verification | Result |
|---|---:|
| Focused answer-generation tests | 19 passed |
| Focused reranking tests | 19 passed |
| Full project test suite | 238 passed |
| Ruff lint checks | Passed |
| Ruff formatting checks | 59 files already formatted |

### Answer-Quality Benchmark Results

Model: `qwen3.5:4b-q4_K_M`

| Scenario | Result |
|---|---|
| Direct subgroup comparison | Citation validation passed |
| Population generalization | Citation validation failed |
| Insufficient evidence for myocardial infarction | Citation validation passed |

Two of the three benchmark answers passed citation validation.

The population-generalization response correctly recognized that subgroup-specific evidence cannot establish a universal conclusion for all elderly patients with atrial fibrillation. However, the model omitted a citation from one factual sentence, so the strict validator rejected the response.

### Known Model Limitation

The local answer-generation model does not consistently follow sentence-level citation requirements.

The application retains strict citation validation and rejects responses that fail validation. This limitation is documented rather than bypassed.

Model fine-tuning and further model optimization are outside the scope of Phase 2.

### Completion Statement

The Phase 2 Biomedical Knowledge RAG implementation, automated regression verification, retrieval evaluation, answer-quality benchmark execution, and documentation have been completed.

The incomplete citation-compliance case is recorded as a known model limitation.

**Phase 2: Completed with documented limitations.**
