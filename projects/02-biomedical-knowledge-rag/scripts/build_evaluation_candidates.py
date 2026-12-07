"""Build a pooled candidate set for biomedical retrieval relevance judgments."""

import asyncio
import csv
from pathlib import Path

import httpx

from biomedical_rag.chunking.biomedical import chunk_biomedical_document
from biomedical_rag.embeddings.service import embed_chunks
from biomedical_rag.evaluation import deduplicate_document_ranking
from biomedical_rag.ingestion.storage import load_biomedical_documents
from biomedical_rag.retrieval.bm25 import BM25Retriever
from biomedical_rag.retrieval.hybrid import search_hybrid_chunks
from biomedical_rag.retrieval.service import search_biomedical_chunks
from biomedical_rag.schemas.chunk import DocumentChunk
from biomedical_rag.schemas.document import BiomedicalDocument
from biomedical_rag.schemas.embedded_chunk import EmbeddedChunk

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CORPUS_PATH = PROJECT_ROOT / "data" / "processed" / "pubmed_corpus.json"
OUTPUT_PATH = PROJECT_ROOT / "data" / "evaluation" / "relevance_judgment_pool_v2.csv"

RETRIEVAL_CHUNK_K = 20

CSV_FIELDS = [
    "query_id",
    "query_text",
    "document_id",
    "source_id",
    "title",
    "abstract",
    "bm25_rank",
    "vector_rank",
    "hybrid_rank",
    "relevance",
]


BENCHMARK_QUERIES = [
    {
        "query_id": "ehr-interoperability",
        "query_text": (
            "How do FHIR and OMOP complement each other "
            "for EHR interoperability and secondary data reuse?"
        ),
        "known_evidence": {"43038538"},
    },
    {
        "query_id": "lab-harmonization",
        "query_text": (
            "How can heterogeneous laboratory test results "
            "and reference intervals be harmonized across medical centers?"
        ),
        "known_evidence": {"43102113"},
    },
    {
        "query_id": "synthetic-ehr",
        "query_text": (
            "How can natural language and large language models "
            "generate synthetic longitudinal EHR patient trajectories?"
        ),
        "known_evidence": {"43056264"},
    },
    {
        "query_id": "llm-reproducibility",
        "query_text": (
            "What practices improve reproducibility and auditability "
            "of open-weight large language model research in medicine?"
        ),
        "known_evidence": {"43058297"},
    },
    {
        "query_id": "ai-causation",
        "query_text": (
            "What evidence is needed to distinguish AI prediction "
            "accuracy from causal effects and clinical benefit?"
        ),
        "known_evidence": {"43085651"},
    },
    {
        "query_id": "non-animal-models",
        "query_text": (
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


def _rank_bm25_documents(
    results: list[tuple[DocumentChunk, float]],
) -> list[str]:
    """Convert BM25 chunk results into a unique document ranking."""

    return deduplicate_document_ranking(chunk.document_id for chunk, _ in results)


def _rank_embedded_documents(
    results: list[tuple[EmbeddedChunk, float]],
) -> list[str]:
    """Convert embedded chunk results into a unique document ranking."""

    return deduplicate_document_ranking(
        embedded_chunk.chunk.document_id for embedded_chunk, _ in results
    )


def _build_candidate_rows(
    query_id: str,
    query_text: str,
    rankings: dict[str, list[str]],
    documents_by_id: dict[str, BiomedicalDocument],
    known_evidence: set[str],
) -> list[dict[str, str]]:
    """Build annotation rows from retrieved and known-evidence documents."""

    rank_positions = {
        method: {document_id: rank for rank, document_id in enumerate(document_ids, start=1)}
        for method, document_ids in rankings.items()
    }

    source_id_to_document_id = {
        document.source_id: document_id for document_id, document in documents_by_id.items()
    }

    missing_evidence = known_evidence.difference(source_id_to_document_id)

    if missing_evidence:
        raise ValueError(
            f"Known evidence documents are missing from corpus: {sorted(missing_evidence)}"
        )

    candidate_ids = set().union(*(set(document_ids) for document_ids in rankings.values()))

    candidate_ids.update(source_id_to_document_id[source_id] for source_id in known_evidence)

    ordered_candidates = sorted(
        candidate_ids,
        key=lambda document_id: (
            min(
                (
                    positions[document_id]
                    for positions in rank_positions.values()
                    if document_id in positions
                ),
                default=float("inf"),
            ),
            document_id,
        ),
    )

    rows: list[dict[str, str]] = []

    for document_id in ordered_candidates:
        document = documents_by_id.get(document_id)

        if document is None:
            raise ValueError(f"Retrieved document does not exist in corpus: {document_id}")

        rows.append(
            {
                "query_id": query_id,
                "query_text": query_text,
                "document_id": document.document_id,
                "source_id": document.source_id,
                "title": document.title,
                "abstract": document.abstract,
                "bm25_rank": str(rank_positions["bm25"].get(document_id, "")),
                "vector_rank": str(rank_positions["vector"].get(document_id, "")),
                "hybrid_rank": str(rank_positions["hybrid"].get(document_id, "")),
                "relevance": "",
            }
        )

    return rows


def _write_candidate_pool(rows: list[dict[str, str]]) -> None:
    """Write the candidate pool without overwriting existing judgments."""

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    if OUTPUT_PATH.exists():
        raise FileExistsError(
            "Candidate pool already exists. Refusing to overwrite it: {OUTPUT_PATH}"
        )

    with OUTPUT_PATH.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


async def build_evaluation_candidates() -> None:
    """Retrieve and pool candidate documents for all benchmark queries."""

    if not CORPUS_PATH.exists():
        raise FileNotFoundError(f"Biomedical corpus not found: {CORPUS_PATH}")

    if OUTPUT_PATH.exists():
        raise FileExistsError(
            f"Candidate pool already exists. Refusing to overwrite it: {OUTPUT_PATH}"
        )

    documents = load_biomedical_documents(CORPUS_PATH)

    if not documents:
        raise ValueError("Biomedical corpus contains no documents.")

    documents_by_id = {document.document_id: document for document in documents}

    chunks = [chunk for document in documents for chunk in chunk_biomedical_document(document)]

    if not chunks:
        raise ValueError("Biomedical corpus produced no chunks.")

    print(f"Loaded documents: {len(documents)}")
    print(f"Generated chunks: {len(chunks)}")

    all_rows: list[dict[str, str]] = []

    async with httpx.AsyncClient(timeout=httpx.Timeout(180.0)) as client:
        print("\nGenerating document embeddings...")

        embedded_chunks = await embed_chunks(chunks, client)

        print(f"Generated embeddings: {len(embedded_chunks)}")

        bm25_retriever = BM25Retriever(chunks)

        for case in BENCHMARK_QUERIES:
            query_id = case["query_id"]
            query_text = case["query_text"]

            print("\n" + "=" * 80)
            print(f"QUERY: {query_id}")
            print("=" * 80)

            bm25_results = bm25_retriever.search(
                query=query_text,
                top_k=RETRIEVAL_CHUNK_K,
            )

            vector_results = await search_biomedical_chunks(
                query=query_text,
                embedded_chunks=embedded_chunks,
                client=client,
                top_k=RETRIEVAL_CHUNK_K,
            )

            hybrid_results = await search_hybrid_chunks(
                query=query_text,
                embedded_chunks=embedded_chunks,
                bm25_retriever=bm25_retriever,
                client=client,
                top_k=RETRIEVAL_CHUNK_K,
                candidate_k=RETRIEVAL_CHUNK_K,
            )

            rankings = {
                "bm25": _rank_bm25_documents(bm25_results),
                "vector": _rank_embedded_documents(vector_results),
                "hybrid": _rank_embedded_documents(hybrid_results),
            }
            query_rows = _build_candidate_rows(
                query_id=query_id,
                query_text=query_text,
                rankings=rankings,
                documents_by_id=documents_by_id,
                known_evidence=case["known_evidence"],
            )

            all_rows.extend(query_rows)

            print(f"BM25 unique documents: {len(rankings['bm25'])}")
            print(f"Vector unique documents: {len(rankings['vector'])}")
            print(f"Hybrid unique documents: {len(rankings['hybrid'])}")
            print(f"Pooled candidate documents: {len(query_rows)}")

    _write_candidate_pool(all_rows)

    print("\n" + "=" * 80)
    print("Candidate pool created successfully.")
    print(f"Query-document pairs: {len(all_rows)}")
    print(f"Output: {OUTPUT_PATH}")
    print("The relevance column is intentionally left blank.")
    print("=" * 80)


def main() -> None:
    asyncio.run(build_evaluation_candidates())


if __name__ == "__main__":
    main()
