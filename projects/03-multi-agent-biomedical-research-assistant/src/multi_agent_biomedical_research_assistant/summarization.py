import re
from collections.abc import Callable
from typing import Any, Protocol

from multi_agent_biomedical_research_assistant.state import (
    BiomedicalResearchState,
)


class EvidenceSummarizer(Protocol):
    """Interface for creating a structured answer from validated claims."""

    def __call__(
        self,
        question: str,
        validation_result: dict[str, Any],
    ) -> dict[str, str]:
        """Return a summary and a citation-supported final answer."""
        ...


class StructuredEvidenceSummarizer:
    """Format validated claims without generating new biomedical claims."""

    VALID_VERDICTS = frozenset(
        {
            "supported",
            "unsupported",
            "contradicted",
        }
    )

    PMID_PATTERN = re.compile(r"\[PMID:\s*(\d+)\s*\]")

    @classmethod
    def _source_pmids(cls, source_quotes: list[Any]) -> list[str]:
        pmids: list[str] = []

        for quote in source_quotes:
            if not isinstance(quote, dict):
                raise TypeError("Validation contains an invalid source quote.")

            pmid = quote.get("pmid")

            if not isinstance(pmid, str) or not pmid.isdigit():
                raise ValueError("Validation contains an invalid source PMID.")

            if pmid not in pmids:
                pmids.append(pmid)

        return pmids

    @classmethod
    def _add_citations(
        cls,
        claim: str,
        source_pmids: list[str],
    ) -> str:
        existing_pmids = set(cls.PMID_PATTERN.findall(claim))

        missing_pmids = [pmid for pmid in source_pmids if pmid not in existing_pmids]

        if not missing_pmids:
            return claim.strip()

        citations = " ".join(f"[PMID: {pmid}]" for pmid in missing_pmids)

        return f"{claim.strip()} {citations}"

    def __call__(
        self,
        question: str,
        validation_result: dict[str, Any],
    ) -> dict[str, str]:
        if not question.strip():
            raise ValueError("The research question must not be empty.")

        claim_checks = validation_result.get("claim_checks")

        if not isinstance(claim_checks, list) or not claim_checks:
            raise ValueError("No validated claims are available for summarization.")

        supported_findings: list[str] = []
        excluded_claims: list[str] = []
        synthesis_claims: list[str] = []

        for index, check in enumerate(claim_checks):
            if not isinstance(check, dict):
                raise TypeError(f"Invalid claim check at index {index}.")

            claim = check.get("claim")
            verdict = check.get("verdict")
            source_quotes = check.get("source_quotes")

            if not isinstance(claim, str) or not claim.strip():
                raise ValueError(f"Claim check {index} contains an invalid claim.")

            if verdict not in self.VALID_VERDICTS:
                raise ValueError(f"Claim check {index} has an invalid verdict.")

            if not isinstance(source_quotes, list):
                raise TypeError(f"Claim check {index} has invalid source quotes.")

            source_pmids = self._source_pmids(source_quotes)

            if verdict == "supported":
                if not source_pmids:
                    raise ValueError(f"Supported claim {index} has no source PMID.")

                cited_claim = self._add_citations(claim, source_pmids)
                target = synthesis_claims if check.get("synthesis") else supported_findings
                target.append(f"- {cited_claim}")

            elif verdict == "contradicted":
                if not source_pmids:
                    raise ValueError(f"Contradicted claim {index} has no source PMID.")

                cited_claim = self._add_citations(claim, source_pmids)
                excluded_claims.append(f"- **Contradicted:** {cited_claim}")

            else:
                if source_pmids:
                    raise ValueError(f"Unsupported claim {index} must not contain source quotes.")

                label = "Not verified" if check.get("auto_rejected") else "Unsupported"
                excluded_claims.append(f"- **{label}:** {claim.strip()}")

        summary = (
            "\n".join(supported_findings)
            if supported_findings
            else "No claims were validated as supported by the supplied abstracts."
        )

        validation_notes = (
            "\n".join(excluded_claims)
            if excluded_claims
            else "No unsupported or contradicted claims were returned by validation."
        )

        synthesis_section = ""

        if synthesis_claims:
            synthesis_section = (
                "## Cross-study synthesis (model-written, requires human review)\n\n"
                + "\n".join(synthesis_claims)
                + "\n\n"
            )

        final_answer = (
            "# Final Research Answer\n\n"
            f"**Research question:** {question.strip()}\n\n"
            "## Evidence-supported findings\n\n"
            f"{summary}\n\n"
            f"{synthesis_section}"
            "## Validation exclusions\n\n"
            f"{validation_notes}\n\n"
            "## Limitations\n\n"
            "- Generated by a small local language model from PubMed abstracts only.\n"
            '- "Supported" means a verbatim quote was found, not that the quote '
            "was proven to support the claim.\n"
            "- Not clinical advice. Qualified human review is required."
        )

        return {
            "summary": summary,
            "final_answer": final_answer,
        }


def create_summarization_node(
    summarizer: EvidenceSummarizer,
) -> Callable[[BiomedicalResearchState], dict[str, object]]:
    """Create a LangGraph-compatible Summarization Agent node."""

    def summarization_node(
        state: BiomedicalResearchState,
    ) -> dict[str, object]:
        question = state.get("question", "").strip()

        if not question:
            raise ValueError("Research question is required for summarization.")

        validation_result = state.get("validation_result")

        if not isinstance(validation_result, dict):
            raise TypeError("Validation result must be a dictionary.")

        return summarizer(question, validation_result)

    return summarization_node
