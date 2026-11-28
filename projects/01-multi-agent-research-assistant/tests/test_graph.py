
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
