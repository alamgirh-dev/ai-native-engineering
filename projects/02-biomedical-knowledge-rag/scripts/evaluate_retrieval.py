"""Run live retrieval against the existing biomedical PubMed corpus."""

import asyncio
import csv
from pathlib import Path

import httpx
from pydantic import ValidationError

from biomedical_rag.chunking.biomedical import chunk_biomedical_document
from biomedical_rag.embeddings.service import embed_chunks
from biomedical_rag.evaluation import (
    build_relevance_by_query,
    evaluate_retrieval_rankings,
)
from biomedical_rag.ingestion.storage import load_biomedical_documents
from biomedical_rag.retrieval.bm25 import BM25Retriever
from biomedical_rag.retrieval.hybrid import search_hybrid_chunks
from biomedical_rag.retrieval.llama_cpp_server import LlamaCppServer
from biomedical_rag.retrieval.reranking import LlamaCppReranker
from biomedical_rag.schemas.evaluation import RelevanceJudgment

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CORPUS_PATH = PROJECT_ROOT / "data" / "processed" / "pubmed_corpus.json"
RELEVANCE_JUDGMENTS_PATH = PROJECT_ROOT / "data" / "evaluation" / "relevance_judgment_pool_v2.csv"

EVALUATION_K = 5

BENCHMARK_QUERIES = [
    {
        "query_id": "ehr-interoperability",
        "query": (
            "How do FHIR and OMOP complement each other "
            "for EHR interoperability and secondary data reuse?"
        ),
        "known_evidence": {"43038538"},
    },
    {
        "query_id": "lab-harmonization",
        "query": (
            "How can heterogeneous laboratory test results "
            "and reference intervals be harmonized across medical centers?"
        ),
        "known_evidence": {"43102113"},
    },
    {
        "query_id": "synthetic-ehr",
        "query": (
            "How can natural language and large language models "
            "generate synthetic longitudinal EHR patient trajectories?"
        ),
        "known_evidence": {"43056264"},
    },
    {
        "query_id": "llm-reproducibility",
        "query": (
            "What practices improve reproducibility and auditability "
            "of open-weight large language model research in medicine?"
        ),
        "known_evidence": {"43058297"},
    },
    {
        "query_id": "ai-causation",
        "query": (
            "What evidence is needed to distinguish AI prediction "
            "accuracy from causal effects and clinical benefit?"
        ),
        "known_evidence": {"43085651"},
    },
    {
        "query_id": "non-animal-models",
        "query": (
            "What non-animal approaches are used in preclinical research, "
            "and what validation and adoption challenges remain?"
        ),
        "known_evidence": {
            "43105020",
            "43052656",
            "43105495",
            "43062726",
        },
    },
]


def load_relevance_judgments(path: Path) -> list[RelevanceJudgment]:
    """Load and validate query-document relevance judgments from CSV."""

    if not path.is_file():
        raise FileNotFoundError(f"Relevance judgment file not found: {path}")

    judgments: list[RelevanceJudgment] = []

    with path.open("r", encoding="utf-8-sig", newline="") as csv_file:
        reader = csv.DictReader(csv_file)

        required_columns = {"query_id", "document_id", "relevance"}
        available_columns = set(reader.fieldnames or [])
        missing_columns = required_columns - available_columns

        if missing_columns:
            raise ValueError(
                f"Relevance judgment CSV is missing required columns: {sorted(missing_columns)}"
            )

        for row_number, row in enumerate(reader, start=2):
            try:
                judgment = RelevanceJudgment.model_validate(
                    {
                        "query_id": row.get("query_id"),
                        "document_id": row.get("document_id"),
                        "relevance": row.get("relevance"),
                    }
                )
            except ValidationError as error:
                raise ValueError(
                    f"Invalid relevance judgment at CSV row {row_number}: {error}"
                ) from error

            judgments.append(judgment)

    if not judgments:
        raise ValueError("Relevance judgment CSV contains no judgments.")

    return judgments


def print_ranked_documents(
    results,
    known_evidence: set[str],
) -> list[str]:
    """Return unique ranked document IDs and print the top 10."""

    seen_document_ids: set[str] = set()
    retrieved_pmids: set[str] = set()
    ranked_document_ids: list[str] = []

    for embedded_chunk, score in results:
        chunk = embedded_chunk.chunk

        if chunk.document_id in seen_document_ids:
            continue

        seen_document_ids.add(chunk.document_id)
        retrieved_pmids.add(chunk.source_id)
        ranked_document_ids.append(chunk.document_id)

        rank = len(ranked_document_ids)

        if rank > 10:
            continue

        print(f"\nRank: {rank}")
        print(f"PMID: {chunk.source_id}")
        print(f"Document ID: {chunk.document_id}")
        print(f"Reranker relevance score: {score:.4f}")
        print(f"Title: {chunk.title}")
        print(f"Evidence excerpt: {chunk.content[:700]}")

    if len(ranked_document_ids) > 10:
        print(f"\nAdditional unique documents included in metrics: {len(ranked_document_ids) - 10}")

    matched_evidence = known_evidence.intersection(retrieved_pmids)
    missing_evidence = known_evidence.difference(retrieved_pmids)

    print("\nKnown evidence retrieval:")
    print(f"Retrieved: {sorted(matched_evidence)}")
    print(f"Not retrieved: {sorted(missing_evidence)}")

    return ranked_document_ids


async def run_retrieval_evaluation() -> None:
    """Run live retrieval and calculate judged benchmark metrics."""

    if not CORPUS_PATH.exists():
        raise FileNotFoundError(f"Biomedical corpus not found: {CORPUS_PATH}")

    documents = load_biomedical_documents(CORPUS_PATH)

    if not documents:
        raise ValueError("Biomedical corpus contains no documents.")

    print(f"Loaded PubMed documents: {len(documents)}")

    chunks = [chunk for document in documents for chunk in chunk_biomedical_document(document)]

    if not chunks:
        raise ValueError("Biomedical corpus produced no chunks.")

    print(f"Generated chunks: {len(chunks)}")

    judgments = load_relevance_judgments(RELEVANCE_JUDGMENTS_PATH)
    relevance_by_query = build_relevance_by_query(judgments)

    benchmark_query_ids = {case["query_id"] for case in BENCHMARK_QUERIES}
    judgment_query_ids = set(relevance_by_query)

    missing_query_ids = benchmark_query_ids - judgment_query_ids
    unexpected_query_ids = judgment_query_ids - benchmark_query_ids

    if missing_query_ids or unexpected_query_ids:
        raise ValueError(
            "Relevance judgment query IDs do not match benchmark queries. "
            f"Missing: {sorted(missing_query_ids)}; "
            f"unexpected: {sorted(unexpected_query_ids)}"
        )

    print(f"Loaded relevance judgments: {len(judgments)}")
    print(f"Evaluation queries: {len(relevance_by_query)}")

    rankings: dict[str, list[str]] = {}

    async with LlamaCppServer(), httpx.AsyncClient(timeout=httpx.Timeout(180.0)) as client:
        print("\nGenerating document embeddings...")

        embedded_chunks = await embed_chunks(chunks, client)

        print(f"Generated embeddings: {len(embedded_chunks)}")

        bm25_retriever = BM25Retriever(chunks)
        reranker = LlamaCppReranker(client=client)

        for case in BENCHMARK_QUERIES:
            query_id = case["query_id"]

            print("\n" + "=" * 90)
            print(f"QUERY ID: {query_id}")
            print("=" * 90)
            print(f"Question: {case['query']}")

            results = await search_hybrid_chunks(
                query=case["query"],
                embedded_chunks=embedded_chunks,
                bm25_retriever=bm25_retriever,
                client=client,
                top_k=20,
                candidate_k=20,
                reranker=reranker,
            )

            print(f"\nRetrieved chunks: {len(results)}")

            ranked_document_ids = print_ranked_documents(
                results=results,
                known_evidence=case["known_evidence"],
            )

            judged_document_ids = set(relevance_by_query[query_id])
            unjudged_document_ids = set(ranked_document_ids) - judged_document_ids

            if unjudged_document_ids:
                raise ValueError(
                    f"Query {query_id!r} retrieved documents without relevance "
                    "judgments: "
                    f"{sorted(unjudged_document_ids)}. "
                    "Add relevance judgments before calculating benchmark metrics."
                )

            rankings[query_id] = ranked_document_ids

    metrics = evaluate_retrieval_rankings(
        rankings=rankings,
        relevance_by_query=relevance_by_query,
        k=EVALUATION_K,
    )

    print("\n" + "=" * 90)
    print("AGGREGATED RETRIEVAL METRICS")
    print("=" * 90)

    print(f"Evaluation queries: {len(rankings)}")
    print(f"Judged query-document pairs: {len(judgments)}")
    print(f"Precision@{EVALUATION_K}: {metrics['precision_at_k']:.4f}")
    print(f"Recall@{EVALUATION_K}: {metrics['recall_at_k']:.4f}")
    print(f"MRR (retrieval depth up to 20): {metrics['mrr']:.4f}")
    print(f"Graded nDCG@{EVALUATION_K}: {metrics['ndcg_at_k']:.4f}")


def main() -> None:
    asyncio.run(run_retrieval_evaluation())


if __name__ == "__main__":
    main()
