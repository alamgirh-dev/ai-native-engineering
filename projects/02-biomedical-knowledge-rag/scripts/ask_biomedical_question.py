import argparse
import asyncio

import httpx

from biomedical_rag.chunking.biomedical import chunk_biomedical_document
from biomedical_rag.embeddings.service import embed_chunks
from biomedical_rag.generation import (
    ANSWER_GENERATION_MODEL,
    INSUFFICIENT_EVIDENCE_RESPONSE,
    generate_biomedical_answer,
)
from biomedical_rag.ingestion.pubmed import (
    fetch_pubmed_article_xml,
    search_pubmed_pmids,
)
from biomedical_rag.parsing.pubmed_xml import parse_pubmed_article_xml
from biomedical_rag.retrieval.bm25 import BM25Retriever
from biomedical_rag.retrieval.hybrid import search_hybrid_chunks
from biomedical_rag.retrieval.llama_cpp_server import LlamaCppServer
from biomedical_rag.retrieval.query_rewriting import rewrite_biomedical_query
from biomedical_rag.retrieval.reranking import LlamaCppReranker


async def fetch_relevant_documents(
    pubmed_query: str,
    client: httpx.AsyncClient,
    max_documents: int,
):
    """Search PubMed and parse matching articles into biomedical documents."""
    pmids = await search_pubmed_pmids(pubmed_query, client)

    print(f"PubMed matching PMIDs: {len(pmids)}")

    if not pmids:
        return []

    documents = []
    skipped_articles = 0

    for pmid in pmids[:max_documents]:
        xml_content = await fetch_pubmed_article_xml(pmid, client)

        try:
            document = parse_pubmed_article_xml(xml_content)
        except ValueError as exc:
            skipped_articles += 1
            print(f"Skipping PMID {pmid}: {exc}")
            continue

        documents.append(document)

    print(f"Successfully parsed documents: {len(documents)}")
    print(f"Skipped articles: {skipped_articles}")

    return documents


async def answer_question(
    question: str,
    max_documents: int = 30,
    top_k: int = 5,
) -> None:
    """Run query-specific biomedical RAG using PubMed and local Ollama."""
    if not question.strip():
        raise ValueError("Question must not be empty.")

    if max_documents < 1:
        raise ValueError("max_documents must be at least 1.")

    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    async with httpx.AsyncClient(timeout=httpx.Timeout(180.0)) as client:
        print("Rewriting the question into a PubMed Boolean query...")

        rewritten_query = await rewrite_biomedical_query(
            query=question,
            client=client,
        )

        print(f"Rewritten PubMed query: {rewritten_query}")
        print("Searching PubMed for relevant articles...")

        documents = await fetch_relevant_documents(
            pubmed_query=rewritten_query,
            client=client,
            max_documents=max_documents,
        )

        if not documents:
            print("\nAnswer:")
            print(INSUFFICIENT_EVIDENCE_RESPONSE)
            return

        chunks = [chunk for document in documents for chunk in chunk_biomedical_document(document)]

        if not chunks:
            print("\nAnswer:")
            print(INSUFFICIENT_EVIDENCE_RESPONSE)
            return

        print(f"Generated chunks: {len(chunks)}")
        print("Generating embeddings with nomic-embed-text:v1.5...")

        embedded_chunks = await embed_chunks(chunks, client)
        bm25_retriever = BM25Retriever(chunks)
        reranker = LlamaCppReranker(client=client)

        print("Running BM25 + vector hybrid retrieval...")

        retrieved_chunks = await search_hybrid_chunks(
            query=question,
            embedded_chunks=embedded_chunks,
            bm25_retriever=bm25_retriever,
            client=client,
            top_k=top_k,
            reranker=reranker,
        )

        print(f"Retrieved chunks: {len(retrieved_chunks)}")

        for index, (embedded_chunk, score) in enumerate(
            retrieved_chunks,
            start=1,
        ):
            chunk = embedded_chunk.chunk

            print(f"\n[{index}] PMID: {chunk.source_id} | Score: {score:.4f} | {chunk.title}")
            print(f"Content:\n{chunk.content}")

        if not retrieved_chunks:
            print("\nAnswer:")
            print(INSUFFICIENT_EVIDENCE_RESPONSE)
            return

        print(f"\nGenerating answer with {ANSWER_GENERATION_MODEL}...")

        answer = await generate_biomedical_answer(
            question=question,
            retrieved_chunks=retrieved_chunks,
            client=client,
        )

        print("\nAnswer:")
        print(answer)


async def run_with_local_reranker_server(
    question: str,
    max_documents: int = 30,
    top_k: int = 5,
) -> None:
    """Run biomedical RAG with an automatically managed reranker server."""

    async with LlamaCppServer():
        await answer_question(
            question=question,
            max_documents=max_documents,
            top_k=top_k,
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ask biomedical questions using PubMed and local Ollama."
    )
    parser.add_argument(
        "question",
        help="Biomedical question to answer.",
    )
    parser.add_argument(
        "--max-documents",
        type=int,
        default=30,
        help="Maximum PubMed articles to fetch (default: 30).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of hybrid retrieval results (default: 5).",
    )

    args = parser.parse_args()

    asyncio.run(
        run_with_local_reranker_server(
            question=args.question,
            max_documents=args.max_documents,
            top_k=args.top_k,
        )
    )


if __name__ == "__main__":
    main()
