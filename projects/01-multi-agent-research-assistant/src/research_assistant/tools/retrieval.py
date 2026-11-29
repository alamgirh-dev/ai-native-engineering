
import hashlib
from datetime import datetime

from research_assistant.schemas.state import (
    Citation,
    EvidenceRecord,
    ResearchTask,
    SourceMetadata,
)
from research_assistant.tools.tavily import TavilySearchResult


def _stable_id(prefix: str, value: str) -> str:
    """Generate a deterministic ID from a string value."""
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]
    return f"{prefix}_{digest}"


def _parse_published_date(value: str | None) -> datetime | None:
    """Parse an ISO-formatted publication date, returning None if invalid."""
    if not value or not value.strip():
        return None

    normalized = value.strip().replace("Z", "+00:00")

    try:
        return datetime.fromisoformat(normalized)
    except ValueError:
        return None


def build_evidence_records(
    task: ResearchTask,
    results: list[TavilySearchResult],
) -> list[EvidenceRecord]:
    """Convert Tavily search results into validated evidence records.

    Each search result becomes one evidence record. Search-result snippets
    are explicitly labeled as snippets, not full source content.
    """
    evidence_records: list[EvidenceRecord] = []

    for result in results:
        source_url = str(result.url)

        source_id = _stable_id("src", source_url)
        citation_id = _stable_id("cit", source_id)
        evidence_id = _stable_id(
            "ev",
            f"{task.task_id}\0{source_id}",
        )

        source = SourceMetadata(
            source_id=source_id,
            title=result.title,
            url=result.url,
            published_at=_parse_published_date(result.published_date),
        )

        citation = Citation(
            citation_id=citation_id,
            source_id=source_id,
        )

        content = (
            "Tavily search-result snippet "
            "(not full page content):\n"
            f"{result.content.strip()}"
        )

        evidence = EvidenceRecord(
            evidence_id=evidence_id,
            task_id=task.task_id,
            content=content,
            sources=[source],
            citations=[citation],
            relevance_score=result.score,
        )

        evidence_records.append(evidence)

    return evidence_records
