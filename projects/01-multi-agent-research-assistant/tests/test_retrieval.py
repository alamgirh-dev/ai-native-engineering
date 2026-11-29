
from research_assistant.schemas.state import ResearchTask
from research_assistant.tools.retrieval import build_evidence_records
from research_assistant.tools.tavily import TavilySearchResult


def make_task(task_id: str = "task_001") -> ResearchTask:
    return ResearchTask(
        task_id=task_id,
        topic="LangGraph architecture",
        instructions="Research multi-agent architecture patterns.",
        expected_output="A summary of architecture patterns.",
        priority=3,
    )


def make_result(
    published_date: str | None = "2026-10-01",
) -> TavilySearchResult:
    return TavilySearchResult(
        title="LangGraph Multi-Agent Architecture",
        url="https://example.com/langgraph",
        content="LangGraph supports stateful multi-agent workflows.",
        score=0.92,
        published_date=published_date,
    )


def test_tavily_result_maps_to_evidence_record() -> None:
    task = make_task()
    result = make_result()

    records = build_evidence_records(task, [result])

    assert len(records) == 1

    evidence = records[0]

    assert evidence.task_id == task.task_id
    assert "not full page content" in evidence.content
    assert "stateful multi-agent workflows" in evidence.content
    assert evidence.relevance_score == 0.92

    assert len(evidence.sources) == 1
    assert evidence.sources[0].title == result.title
    assert str(evidence.sources[0].url) == str(result.url)
    assert evidence.sources[0].published_at is not None

    assert len(evidence.citations) == 1
    assert evidence.citations[0].source_id == evidence.sources[0].source_id
    assert evidence.citations[0].quoted_text is None


def test_ids_are_deterministic() -> None:
    task = make_task()
    result = make_result()

    first = build_evidence_records(task, [result])[0]
    second = build_evidence_records(task, [result])[0]

    assert first.evidence_id == second.evidence_id
    assert first.sources[0].source_id == second.sources[0].source_id
    assert first.citations[0].citation_id == second.citations[0].citation_id


def test_source_and_citation_ids_are_shared_across_tasks() -> None:
    result = make_result()

    first = build_evidence_records(make_task("task_001"), [result])[0]
    second = build_evidence_records(make_task("task_002"), [result])[0]

    assert first.evidence_id != second.evidence_id
    assert first.sources[0].source_id == second.sources[0].source_id
    assert first.citations[0].citation_id == second.citations[0].citation_id


def test_invalid_publication_date_returns_none() -> None:
    task = make_task()
    result = make_result(published_date="not-a-valid-date")

    records = build_evidence_records(task, [result])

    assert records[0].sources[0].published_at is None


def test_empty_results_return_empty_list() -> None:
    records = build_evidence_records(make_task(), [])

    assert records == []
