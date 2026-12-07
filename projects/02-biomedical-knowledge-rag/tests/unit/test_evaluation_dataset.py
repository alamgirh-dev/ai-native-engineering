"""Tests for biomedical retrieval evaluation dataset schemas."""

from datetime import date

import pytest
from biomedical_rag.schemas.evaluation import (
    EvaluationDataset,
    EvaluationQuery,
    RelevanceJudgment,
)
from pydantic import ValidationError

from biomedical_rag.schemas.document import BiomedicalDocument


def _create_document(document_id: str) -> BiomedicalDocument:
    return BiomedicalDocument(
        document_id=document_id,
        title="Atrial fibrillation and anticoagulation",
        abstract="Anticoagulation is used to reduce stroke risk in atrial fibrillation.",
        source="Test Journal",
        source_id=document_id.removeprefix("pubmed:"),
        published_date=date(2024, 1, 1),
    )


def test_evaluation_dataset_accepts_valid_data() -> None:
    dataset = EvaluationDataset(
        dataset_id="af-anticoagulation-v1",
        name="Atrial Fibrillation and Anticoagulation",
        version="1.0",
        documents=[_create_document("pubmed:12345678")],
        queries=[
            EvaluationQuery(
                query_id="q1",
                query_text="How does anticoagulation reduce stroke risk in atrial fibrillation?",
            )
        ],
        judgments=[
            RelevanceJudgment(
                query_id="q1",
                document_id="pubmed:12345678",
                relevance=2,
            )
        ],
    )

    assert dataset.dataset_id == "af-anticoagulation-v1"
    assert len(dataset.documents) == 1
    assert len(dataset.queries) == 1
    assert dataset.judgments[0].relevance == 2


def test_evaluation_dataset_rejects_unknown_document_reference() -> None:
    with pytest.raises(ValidationError, match="unknown document"):
        EvaluationDataset(
            dataset_id="af-anticoagulation-v1",
            name="Atrial Fibrillation and Anticoagulation",
            version="1.0",
            documents=[_create_document("pubmed:12345678")],
            queries=[
                EvaluationQuery(
                    query_id="q1",
                    query_text="What is the role of anticoagulation?",
                )
            ],
            judgments=[
                RelevanceJudgment(
                    query_id="q1",
                    document_id="pubmed:99999999",
                    relevance=2,
                )
            ],
        )


def test_evaluation_dataset_rejects_unknown_query_reference() -> None:
    with pytest.raises(ValidationError, match="unknown query"):
        EvaluationDataset(
            dataset_id="af-anticoagulation-v1",
            name="Atrial Fibrillation and Anticoagulation",
            version="1.0",
            documents=[_create_document("pubmed:12345678")],
            queries=[
                EvaluationQuery(
                    query_id="q1",
                    query_text="What is the role of anticoagulation?",
                )
            ],
            judgments=[
                RelevanceJudgment(
                    query_id="q999",
                    document_id="pubmed:12345678",
                    relevance=2,
                )
            ],
        )


def test_relevance_judgment_rejects_score_outside_zero_to_two() -> None:
    with pytest.raises(ValidationError):
        RelevanceJudgment(
            query_id="q1",
            document_id="pubmed:12345678",
            relevance=3,
        )
