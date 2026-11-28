import pytest
from pydantic import ValidationError

from research_assistant.schemas.state import FinalReport


def test_valid_final_report_is_created():
    report = FinalReport(
        content="The research findings are summarized here.",
        used_evidence_ids=["evidence_001", "evidence_002"],
        used_citation_ids=["citation_001"],
        limitations=["Limited source coverage."],
    )

    assert report.content == "The research findings are summarized here."
    assert len(report.used_evidence_ids) == 2
    assert len(report.used_citation_ids) == 1


def test_final_report_rejects_empty_content():
    with pytest.raises(ValidationError):
        FinalReport(content="   ")


def test_final_report_rejects_duplicate_evidence_ids():
    with pytest.raises(ValidationError, match="Duplicate evidence IDs"):
        FinalReport(
            content="Research findings.",
            used_evidence_ids=["evidence_001", "evidence_001"],
        )


def test_final_report_rejects_duplicate_citation_ids():
    with pytest.raises(ValidationError, match="Duplicate citation IDs"):
        FinalReport(
            content="Research findings.",
            used_citation_ids=["citation_001", "citation_001"],
        )


def test_final_report_uses_default_values():
    report = FinalReport(content="Research findings.")

    assert report.used_evidence_ids == []
    assert report.used_citation_ids == []
    assert report.limitations == []
    assert report.generated_at is not None