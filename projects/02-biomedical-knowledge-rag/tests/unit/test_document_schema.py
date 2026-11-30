from datetime import date

import pytest
from pydantic import ValidationError

from biomedical_rag.schemas.document import BiomedicalDocument


def test_valid_biomedical_document():
    document = BiomedicalDocument(
        document_id="doc-001",
        title="Example biomedical study",
        abstract="This is a sample abstract for testing.",
        source="PubMed",
        source_id="12345678",
        published_date=date(2025, 1, 15),
        authors=["Author One", "Author Two"],
        url="https://pubmed.ncbi.nlm.nih.gov/12345678/",
        metadata={"publication_type": "Review"},
    )

    assert document.document_id == "doc-001"
    assert document.source == "PubMed"
    assert len(document.authors) == 2


def test_document_requires_title():
    with pytest.raises(ValidationError):
        BiomedicalDocument(
            document_id="doc-002",
            abstract="Sample abstract.",
            source="PubMed",
            source_id="12345678",
        )


def test_document_rejects_empty_abstract():
    with pytest.raises(ValidationError):
        BiomedicalDocument(
            document_id="doc-003",
            title="Example study",
            abstract="",
            source="PubMed",
            source_id="12345678",
        )


def test_document_rejects_unexpected_fields():
    with pytest.raises(ValidationError):
        BiomedicalDocument(
            document_id="doc-004",
            title="Example study",
            abstract="Sample abstract.",
            source="PubMed",
            source_id="12345678",
            unexpected_field="not allowed",
        )
