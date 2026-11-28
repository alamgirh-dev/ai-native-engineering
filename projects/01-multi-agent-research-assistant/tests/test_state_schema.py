
import pytest
from pydantic import ValidationError

from research_assistant.schemas.state import (
    Citation,
    EvidenceRecord,
    SourceMetadata,
)


def make_source(source_id: str = "src_001") -> SourceMetadata:
    return SourceMetadata(
        source_id=source_id,
        title="Research Paper",
        url="https://example.org/paper",
    )


def make_citation(
    citation_id: str = "cite_001",
    source_id: str = "src_001",
) -> Citation:
    return Citation(
        citation_id=citation_id,
        source_id=source_id,
        locator="Page 10",
    )


def test_valid_evidence_record_is_created():
    evidence = EvidenceRecord(
        evidence_id="ev_001",
        task_id="task_001",
        content="Research finding",
        sources=[make_source()],
        citations=[make_citation()],
        relevance_score=0.92,
    )

    assert evidence.evidence_id == "ev_001"
    assert evidence.sources[0].source_id == "src_001"


def test_citation_must_reference_an_existing_source():
    with pytest.raises(ValidationError, match="unknown source_id"):
        EvidenceRecord(
            evidence_id="ev_001",
            task_id="task_001",
            content="Research finding",
            sources=[make_source()],
            citations=[make_citation(source_id="src_unknown")],
        )


def test_duplicate_source_ids_are_rejected():
    with pytest.raises(ValidationError, match="Duplicate source_id"):
        EvidenceRecord(
            evidence_id="ev_001",
            task_id="task_001",
            content="Research finding",
            sources=[
                make_source("src_001"),
                make_source("src_001"),
            ],
        )


def test_duplicate_citation_ids_are_rejected():
    with pytest.raises(ValidationError, match="Duplicate citation_id"):
        EvidenceRecord(
            evidence_id="ev_001",
            task_id="task_001",
            content="Research finding",
            sources=[make_source()],
            citations=[
                make_citation("cite_001"),
                make_citation("cite_001"),
            ],
        )


@pytest.mark.parametrize("score", [-0.1, 1.1])
def test_relevance_score_out_of_range_is_rejected(score: float):
    with pytest.raises(ValidationError):
        EvidenceRecord(
            evidence_id="ev_001",
            task_id="task_001",
            content="Research finding",
            relevance_score=score,
        )
