# Biomedical Knowledge RAG — API Reference

## 1. Overview

Biomedical Knowledge RAG is a Python-based biomedical retrieval-augmented generation application. It retrieves biomedical literature from PubMed, parses and chunks documents, generates embeddings, performs hybrid retrieval and neural reranking, and generates evidence-grounded answers with PMID citation validation.

The project currently exposes:

- Command-line interfaces (CLI)
- Importable Python modules and functions
- Local Ollama and llama.cpp service integrations

**HTTP API status:** The current implementation does not expose a FastAPI application or HTTP REST endpoints. Although FastAPI and Uvicorn are listed in `pyproject.toml`, no HTTP application or REST routes are currently implemented.

## 2. Requirements

- Python `>=3.13,<3.14`
- Git
- Ollama
- Required Ollama models
- A compatible llama.cpp `llama-server` executable
- Internet connectivity for PubMed requests and initial model downloads

Install the project and development dependencies from the project root:

```powershell
python -m pip install -e ".[dev]"
```

## 3. Command-Line Interface

Run all commands from the project root with the project virtual environment active.

### 3.1 Ask a Biomedical Question

Entry point:

` scripts/ask_biomedical_question.py `

Command:

```powershell
python scripts/ask_biomedical_question.py "In elderly patients with Alzheimer's disease and atrial fibrillation, is anticoagulation associated with a lower incidence of ischemic stroke?"
```

Arguments:

| Argument | Required | Default | Description |
|---|---|---:|---|
| `question` | Yes | — | Biomedical question to investigate |
| `--max-documents` | No | 30 | Maximum number of PubMed articles to fetch |
| `--top-k` | No | 5 | Number of final retrieved chunks |

Example with explicit parameters:

```powershell
python scripts/ask_biomedical_question.py "Your biomedical question" --max-documents 30 --top-k 5
```

Workflow:

1. Rewrites the clinical question into a PubMed Boolean query.
2. Searches PubMed using NCBI E-utilities.
3. Fetches matching article XML.
4. Parses article metadata and abstracts.
5. Generates biomedical document chunks.
6. Generates embeddings through Ollama.
7. Performs BM25 and vector hybrid retrieval.
8. Reranks candidate evidence using the local Qwen3 reranker.
9. Selects evidence for answer generation.
10. Generates an answer using the configured answer-generation model.
11. Validates PMID citations against retrieved evidence.

The script manages the llama.cpp reranker server lifecycle automatically. It starts the server when necessary and stops only the process it started.

If no usable evidence is retrieved, the application returns an insufficient-evidence response.

### 3.2 Ingest a Local PubMed Corpus

Entry point:

` scripts/ingest_corpus.py `

Command:

```powershell
python scripts/ingest_corpus.py
```

This script executes the configured PubMed ingestion workflow and stores processed biomedical documents at:

`data/processed/pubmed_corpus.json`

### 3.3 Evaluate Retrieval Quality

Entry point:

` scripts/evaluate_retrieval.py `

Command:

```powershell
python scripts/evaluate_retrieval.py
```

The retrieval evaluation workflow:

- Loads the local biomedical corpus.
- Generates chunks and embeddings.
- Performs lexical and vector retrieval.
- Applies hybrid ranking and reranking.
- Loads manually reviewed relevance judgments.
- Calculates retrieval quality metrics.

Input dataset:

`data/evaluation/relevance_judgment_pool_v2.csv`

### 3.4 Evaluate Answer Quality

Entry point:

` scripts/evaluate_answer_quality.py `

Command:

```powershell
python scripts/evaluate_answer_quality.py
```

The benchmark evaluates three representative scenarios:

1. Direct subgroup comparison.
2. Population-level generalization.
3. Insufficient evidence for myocardial infarction.

The benchmark is a small qualitative evaluation. Results require manual interpretation and should not be treated as comprehensive clinical answer-quality validation.

## 4. Python Module Interfaces

The application also exposes importable Python modules under:

`src/biomedical_rag/`

The following table lists the principal public-facing interfaces.

| Module | Principal interfaces | Responsibility |
|---|---|---|
| `biomedical_rag.ingestion.pubmed` | `search_pubmed_pmids`, `fetch_pubmed_article_xml` | PubMed ESearch and EFetch requests |
| `biomedical_rag.ingestion.service` | `ingest_pubmed_document`, `ingest_pubmed_documents`, `ingest_and_save_pubmed_documents` | PubMed ingestion orchestration |
| `biomedical_rag.ingestion.storage` | `save_biomedical_documents`, `load_biomedical_documents` | Biomedical document persistence |
| `biomedical_rag.parsing.pubmed_xml` | `parse_pubmed_article_xml` | PubMed XML parsing |
| `biomedical_rag.chunking.biomedical` | `chunk_biomedical_document` | Biomedical text chunking |
| `biomedical_rag.embeddings.ollama` | `embed_document`, `embed_query` | Ollama embedding requests |
| `biomedical_rag.embeddings.service` | `embed_chunks` | Chunk embedding orchestration |
| `biomedical_rag.retrieval.bm25` | `BM25Retriever` | Lexical retrieval |
| `biomedical_rag.retrieval.similarity` | `cosine_similarity`, `retrieve_by_similarity` | Vector similarity calculations |
| `biomedical_rag.retrieval.metadata` | `filter_embedded_chunks` | Metadata-based filtering |
| `biomedical_rag.retrieval.service` | `search_biomedical_chunks` | Vector retrieval service |
| `biomedical_rag.retrieval.hybrid` | `search_hybrid_chunks` | Hybrid retrieval and reranking |
| `biomedical_rag.retrieval.query_rewriting` | `rewrite_biomedical_query` | Clinical query rewriting for PubMed |
| `biomedical_rag.retrieval.reranking` | `OllamaReranker`, `LlamaCppReranker` | Candidate evidence reranking |
| `biomedical_rag.retrieval.llama_cpp_server` | `LlamaCppServer` | Local reranker server lifecycle |
| `biomedical_rag.generation` | `generate_biomedical_answer` | Evidence-grounded answer generation |
| `biomedical_rag.citation_validation` | `validate_answer_citations`, `CitationValidationError` | Strict PMID citation validation |
| `biomedical_rag.evaluation` | `precision_at_k`, `recall_at_k`, `reciprocal_rank`, `mean_reciprocal_rank`, `ndcg_at_k`, `graded_ndcg_at_k`, `evaluate_retrieval_rankings` | Retrieval evaluation metrics |

### Async and HTTP client conventions

Functions performing network operations are asynchronous and generally accept an `httpx.AsyncClient` supplied by the caller.

Example:

```python
import asyncio

import httpx

from biomedical_rag.ingestion.pubmed import search_pubmed_pmids


async def main() -> None:
    query = 'Aged[mh] AND "Alzheimer Disease"[mh]'

    async with httpx.AsyncClient(timeout=60.0) as client:
        pmids = await search_pubmed_pmids(query, client)

    print(pmids)


asyncio.run(main())
```

For complete signatures, parameter constraints, return types, and exceptions, consult the corresponding Python source files and their docstrings.

## 5. Local Service Configuration

### 5.1 Ollama

Default service URL:

`http://localhost:11434`

Current model configuration:

| Component | Model |
|---|---|
| Answer generation | `qwen2.5:3b` |
| Query rewriting | `qwen3.5:4b-q4_K_M` |
| Embeddings | `nomic-embed-text:v1.5` |

Verify installed models:

```powershell
ollama list
```

Required models:

```powershell
ollama pull qwen2.5:3b
ollama pull qwen3.5:4b-q4_K_M
ollama pull nomic-embed-text:v1.5
```

### 5.2 llama.cpp Reranker

The application uses a local Qwen3 Reranker 0.6B GGUF model through llama.cpp.

Default server configuration:

| Setting | Value |
|---|---|
| Host | `127.0.0.1` |
| Port | `9931` |
| Context size | `8192` |
| GPU device | `Vulkan0` |
| GPU layers | `99` |
| Reranker model | Qwen3-Reranker-0.6B GGUF |

Default reranking endpoint:

`http://127.0.0.1:9931/v1/rerank`

The model is configured using the Hugging Face repository identifier in the application source. The first server startup may require downloading the model.

### 5.3 Environment Variable

The optional environment variable is:

`LLAMA_SERVER_EXECUTABLE`

It specifies the full path to `llama-server.exe` when the executable is not discoverable through `PATH`.

Create the local environment file:

```powershell
Copy-Item .env.example .env
```

Example `.env`:

```dotenv
LLAMA_SERVER_EXECUTABLE=C:\path\to\llama-server.exe
```

Leave the value empty if `llama-server` is already available on `PATH`.

The application uses `python-dotenv` to load this optional setting in the llama.cpp server module.

**Configuration limitation:** Answer model names, query-rewriting model names, embedding model names, Ollama URLs, reranker URL, server port, and GPU settings are currently defined as source-code constants. They are not configurable through `.env`.

Do not commit the local `.env` file. It is excluded by `.gitignore`.

## 6. Data and Evaluation Artifacts

| Path | Description |
|---|---|
| `data/processed/pubmed_corpus.json` | Processed PubMed document corpus |
| `data/evaluation/relevance_judgment_pool.csv` | Earlier retrieval relevance dataset |
| `data/evaluation/relevance_judgment_pool_v2.csv` | Expanded manually reviewed relevance dataset |
| `docs/initial_retrieval_evaluation.md` | Initial retrieval evaluation report |
| `docs/retrieval-evaluation-report.md` | Expanded retrieval evaluation report |

The expanded retrieval evaluation uses six queries and 145 manually reviewed query-document pairs.

Reported metrics:

| Metric | Result |
|---|---:|
| Precision@5 | 0.4333 |
| Recall@5 | 0.6964 |
| MRR@20 | 1.0000 |
| Graded nDCG@5 | 0.8049 |

Recall is measured against the manually judged candidate pool, not the complete PubMed corpus.

## 7. Citation Validation and Safety

The answer-generation workflow validates citations against the retrieved evidence.

The validator checks:

- Non-empty answer content.
- Presence of PMID citations.
- Citation formatting.
- Sentence-level citation coverage.
- Whether cited PMIDs belong to the retrieved evidence.

Unsupported or improperly formatted citations are rejected. The generation workflow may retry with stricter citation instructions.

Citation validation confirms formatting and source membership. It does not independently prove that a cited article supports every factual claim.

The application is an engineering and research demonstration, not a clinical decision-support system. It must not be used as a substitute for professional medical judgment or for individualized diagnosis and treatment.

Only public or otherwise approved biomedical documents should be used. Do not use identifiable patient records or confidential clinical information in the current development workflow.

## 8. Testing and Quality Checks

Run the full test suite:

```powershell
python -m pytest -q
```

Run Ruff lint checks:

```powershell
ruff check .
```

Check formatting:

```powershell
ruff format --check .
```

Latest recorded verification:

| Check | Result |
|---|---:|
| Full pytest suite | 241 passed |
| Ruff lint | Passed |
| Ruff formatting | 59 files already formatted |

The integration tests use mocked HTTP responses. They do not independently establish that every live PubMed and model-driven application workflow succeeds.

## 9. Known Limitations

- The local corpus is limited and does not represent all PubMed literature.
- Retrieval evaluation uses a small set of six queries.
- Recall is measured against manually judged candidates.
- Answer-quality evaluation covers only three scenarios.
- Citation membership does not guarantee claim-level factual support.
- Prompt-guided abstention is not a calibrated confidence mechanism.
- The Qwen3.5-generated clinical query returned zero PMIDs during final live verification, while the separately tested canonical query returned four.
- The final live application therefore stopped before article ingestion, embeddings, retrieval, reranking, and answer generation.
- Two of three Qwen3.5 answer-quality benchmark scenarios passed strict citation validation. The population-generalization scenario failed because one factual sentence lacked a citation.

Strict citation validation remains enabled. It has not been weakened to conceal the model limitation.

## 10. Final Phase 2 Status

The Biomedical Knowledge RAG implementation, retrieval evaluation, answer-quality benchmarking, documentation, and automated regression checks are in place.

Automated verification is successful, with 241 tests passing and Ruff checks passing.

However, the final live end-to-end workflow is not fully verified because the generated PubMed query returned zero matching PMIDs. The citation-compliance limitation is also documented.

**Phase 2 acceptance: PARTIAL — implementation and automated regression checks are complete, but live end-to-end verification remains incomplete.**
