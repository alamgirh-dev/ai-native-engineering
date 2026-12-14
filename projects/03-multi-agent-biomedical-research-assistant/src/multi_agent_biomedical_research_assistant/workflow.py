from collections.abc import Callable
from typing import Any

from langgraph.graph import END, START, StateGraph

from multi_agent_biomedical_research_assistant.state import (
    BiomedicalResearchState,
)

WorkflowNode = Callable[
    [BiomedicalResearchState],
    dict[str, object],
]


def _with_workflow_trace(
    agent_name: str,
    node: WorkflowNode,
) -> WorkflowNode:
    """Wrap an agent node and record successful execution."""

    def traced_node(
        state: BiomedicalResearchState,
    ) -> dict[str, object]:
        updates = node(state)

        trace: list[dict[str, Any]] = [
            *state.get("workflow_trace", []),
            {
                "agent": agent_name,
                "status": "completed",
            },
        ]

        return {
            **updates,
            "workflow_trace": trace,
        }

    return traced_node


def create_research_workflow(
    query_planning_node: WorkflowNode,
    retrieval_node: WorkflowNode,
    evidence_analysis_node: WorkflowNode,
    validation_node: WorkflowNode,
    summarization_node: WorkflowNode,
    checkpointer: Any | None = None,
):
    """Create the Query Planning to Summarization workflow."""

    graph = StateGraph(BiomedicalResearchState)
    graph.add_node(
        "query_planning",
        _with_workflow_trace(
            "query_planning",
            query_planning_node,
        ),
    )

    graph.add_node(
        "evidence_analysis",
        _with_workflow_trace(
            "evidence_analysis",
            evidence_analysis_node,
        ),
    )

    graph.add_node(
        "retrieval",
        _with_workflow_trace(
            "retrieval",
            retrieval_node,
        ),
    )
    graph.add_node(
        "validation",
        _with_workflow_trace(
            "validation",
            validation_node,
        ),
    )
    graph.add_node(
        "summarization",
        _with_workflow_trace(
            "summarization",
            summarization_node,
        ),
    )

    graph.add_edge(START, "query_planning")
    graph.add_edge("query_planning", "retrieval")
    graph.add_edge("retrieval", "evidence_analysis")
    graph.add_edge("evidence_analysis", "validation")
    graph.add_edge("validation", "summarization")
    graph.add_edge("summarization", END)

    return graph.compile(checkpointer=checkpointer)
