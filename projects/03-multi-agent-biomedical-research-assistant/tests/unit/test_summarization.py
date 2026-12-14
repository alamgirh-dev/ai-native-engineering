import pytest

from multi_agent_biomedical_research_assistant.summarization import (
    StructuredEvidenceSummarizer,
)


def check(claim: str, verdict: str, pmid: str | None = None) -> dict:
    quotes = [{"pmid": pmid, "quote": "q"}] if pmid else []
    return {"claim": claim, "verdict": verdict, "source_quotes": quotes}


def test_only_supported_claims_are_presented_as_findings() -> None:
    result = StructuredEvidenceSummarizer()(
        "Question?",
        {
            "claim_checks": [
                check("Supported finding.", "supported", "111"),
                check("Opposite finding.", "contradicted", "222"),
                check("Unknown finding.", "unsupported"),
            ]
        },
    )

    assert result["summary"] == "- Supported finding. [PMID: 111]"
    assert "**Contradicted:** Opposite finding. [PMID: 222]" in result["final_answer"]
    assert "**Unsupported:** Unknown finding." in result["final_answer"]


def test_supported_claim_without_source_is_rejected() -> None:
    with pytest.raises(ValueError, match="no source PMID"):
        StructuredEvidenceSummarizer()(
            "Question?", {"claim_checks": [check("Finding.", "supported")]}
        )
