import re
from collections.abc import Collection

PMID_CITATION_PATTERN = re.compile(r"\[PMID:\s*(\d+)\]")


class CitationValidationError(ValueError):
    """Raised when an answer contains missing or unsupported PMID citations."""


def validate_answer_citations(
    answer: str,
    allowed_pmids: Collection[str],
) -> tuple[str, ...]:
    """Validate that an answer cites only PMIDs from retrieved evidence."""
    if not answer.strip():
        raise CitationValidationError("Answer must not be empty.")

    if not allowed_pmids:
        raise CitationValidationError("Cannot validate citations without retrieved evidence.")

    cited_pmids = tuple(PMID_CITATION_PATTERN.findall(answer))

    if not cited_pmids:
        raise CitationValidationError("Answer must contain at least one PMID citation.")

    unsupported_pmids = sorted(set(cited_pmids) - set(allowed_pmids))

    if unsupported_pmids:
        unsupported = ", ".join(unsupported_pmids)
        raise CitationValidationError(f"Answer contains unsupported PMID citations: {unsupported}.")

    return cited_pmids
