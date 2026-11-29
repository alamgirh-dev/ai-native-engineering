import pytest

from research_assistant.graph.builder import build_graph
from research_assistant.schemas.state import ReviewDecision


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.anyio
async def test_research_graph_initializes_state():
    graph = build_graph()

    result = await graph.ainvoke(
        {
            "research_question": "How do multi-agent AI systems work?",
            "session_id": "test_session_001",
        }
    )

    assert result["research_question"] == (
        "How do multi-agent AI systems work?"
    )
    assert result["session_id"] == "test_session_001"
    assert result["research_cycle"] == 0
    assert result["max_research_cycles"] == 2
    assert result["evidence"] == []
    assert result["task_outcomes"] == []
    assert result["review_history"] == []
    assert result["errors"] == []
    assert result["status"] == "completed"
    assert result["final_report"].used_evidence_ids == []
    assert "No evidence was collected" in result["final_report"].content
    assert result["final_report"].limitations


@pytest.mark.anyio
async def test_research_graph_dispatches_tasks_to_parallel_researchers(
    monkeypatch,
):
    async def fake_verify_analysis(analysis, evidence):
        return ReviewDecision(
            sufficient=True,
            needs_more_research=False,
            gaps=[],
            contradictions=[],
            feedback="Mock verification for graph testing.",
            recommended_next_tasks=[],
        )

    monkeypatch.setattr(
        "research_assistant.graph.builder.verify_analysis",
        fake_verify_analysis,
    )

    class FakeTavilySearchClient:
        async def search(
            self,
            query,
            max_results=5,
            search_depth="basic",
        ):
            return []

    monkeypatch.setattr(
        "research_assistant.graph.builder.TavilySearchClient",
        FakeTavilySearchClient,
    )

    graph = build_graph()

    tasks = [
        {
            "task_id": "task_001",
            "topic": "Agent orchestration",
            "instructions": "Investigate agent orchestration patterns.",
            "expected_output": "A summary of orchestration patterns.",
            "priority": 5,
        },
        {
            "task_id": "task_002",
            "topic": "State management",
            "instructions": "Investigate shared state management.",
            "expected_output": "A summary of state management approaches.",
            "priority": 4,
        },
        {
            "task_id": "task_003",
            "topic": "Multi-agent coordination",
            "instructions": "Investigate coordination between agents.",
            "expected_output": "A summary of coordination strategies.",
            "priority": 3,
        },
    ]

    result = await graph.ainvoke(
        {
            "research_question": "How do multi-agent AI systems work?",
            "session_id": "parallel_test_001",
            "research_tasks": tasks,
        }
    )

    outcomes = result["task_outcomes"]

    expected_task_ids = {
        "task_001",
        "task_002",
        "task_003",
        "task_001_followup_1",
        "task_002_followup_1",
        "task_003_followup_1",
        "task_001_followup_1_followup_2",
        "task_002_followup_1_followup_2",
        "task_003_followup_1_followup_2",
    }

    assert len(outcomes) == 9
    assert {outcome.task_id for outcome in outcomes} == expected_task_ids
    assert all(outcome.status == "partial" for outcome in outcomes)

    assert result["research_cycle"] == 2
    assert result["max_research_cycles"] == 2
    assert len(result["review_history"]) == 3

    decision = result["review_decision"]

    assert decision.sufficient is False
    assert decision.needs_more_research is True
    assert len(decision.gaps) == 3
    assert decision.recommended_next_tasks == []
    assert result["status"] == "completed"
    assert result["final_report"].used_evidence_ids == []
    assert result["final_report"].limitations
    assert "Limitations and Uncertainty" in result["final_report"].content
