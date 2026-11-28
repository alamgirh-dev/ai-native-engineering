
from research_assistant.graph.builder import build_graph


def test_research_graph_initializes_state():
    graph = build_graph()

    result = graph.invoke(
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
    assert result["status"] == "pending"


def test_research_graph_dispatches_tasks_to_parallel_researchers():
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

    result = graph.invoke(
        {
            "research_question": "How do multi-agent AI systems work?",
            "session_id": "parallel_test_001",
            "research_tasks": tasks,
        }
    )

    outcomes = result["task_outcomes"]

    assert len(outcomes) == 3
    assert {outcome.task_id for outcome in outcomes} == {
        "task_001",
        "task_002",
        "task_003",
    }
    assert all(outcome.status == "partial" for outcome in outcomes)
    
    assert result["status"] == "reviewing"

    decision = result["review_decision"]

    assert decision.sufficient is False
    assert decision.needs_more_research is True
    assert len(decision.gaps) == 3
    assert len(decision.recommended_next_tasks) == 3
    assert len(result["review_history"]) == 1
