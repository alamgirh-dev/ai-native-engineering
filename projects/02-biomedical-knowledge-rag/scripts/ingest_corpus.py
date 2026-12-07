"""Ingest and persist a reproducible PubMed corpus."""

import asyncio
from pathlib import Path

import httpx

from biomedical_rag.ingestion.service import ingest_and_save_pubmed_documents


async def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    corpus_path = project_root / "data" / "processed" / "pubmed_corpus.json"

    async with httpx.AsyncClient(timeout=60.0) as client:
        documents = await ingest_and_save_pubmed_documents(
            query="biomedical research[Title/Abstract] AND hasabstract",
            client=client,
            path=corpus_path,
        )

    print(f"Successfully ingested {len(documents)} PubMed documents.")
    print(f"Corpus saved to: {corpus_path}")


if __name__ == "__main__":
    asyncio.run(main())
