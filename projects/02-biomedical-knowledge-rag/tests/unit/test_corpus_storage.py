"""Tests for persistent biomedical corpus storage."""

from datetime import date

from biomedical_rag.ingestion.storage import (
    load_biomedical_documents,
    save_biomedical_documents,
)

from biomedical_rag.schemas.document import BiomedicalDocument


def create_document() -> BiomedicalDocument:
    """Create a representative biomedical document for storage tests."""

    return BiomedicalDocument(
        document_id="pubmed:123456",
        title="A biomedical research article",
        abstract="This is a representative biomedical abstract.",
        source="PubMed",
        source_id="123456",
        published_date=date(2024, 1, 15),
        authors=["Author One", "Author Two"],
        url="https://pubmed.ncbi.nlm.nih.gov/123456/",
        metadata={
            "journal": "Example Journal",
            "publication_type": "Journal Article",
        },
    )


def test_save_and_load_biomedical_documents_round_trip(tmp_path) -> None:
    documents = [create_document()]
    storage_path = tmp_path / "corpus.json"

    save_biomedical_documents(documents, storage_path)
    loaded_documents = load_biomedical_documents(storage_path)

    assert loaded_documents == documents


def test_save_biomedical_documents_supports_multiple_documents(tmp_path) -> None:
    documents = [
        create_document(),
        create_document().model_copy(
            update={
                "document_id": "pubmed:654321",
                "source_id": "654321",
                "title": "Another biomedical research article",
            }
        ),
    ]
    storage_path = tmp_path / "corpus.json"

    save_biomedical_documents(documents, storage_path)
    loaded_documents = load_biomedical_documents(storage_path)

    assert len(loaded_documents) == 2
    assert [document.document_id for document in loaded_documents] == [
        "pubmed:123456",
        "pubmed:654321",
    ]


def test_load_biomedical_documents_rejects_invalid_document_data(tmp_path) -> None:
    storage_path = tmp_path / "invalid.json"
    storage_path.write_text('[{"document_id": ""}]', encoding="utf-8")

    try:
        load_biomedical_documents(storage_path)
    except ValueError:
        pass
    else:
        raise AssertionError("Expected invalid document data to raise ValueError.")
