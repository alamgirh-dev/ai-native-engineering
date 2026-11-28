
from langgraph.graph import END, START, StateGraph

from research_assistant.schemas.state import ResearchState


def initialize_state(state: ResearchState) -> dict:
    """Initialize the shared research workflow state."""
    return {
        "research_cycle": 0,
        "max_research_cycles": 2,
        "evidence": [],
        "task_outcomes": [],
        "review_history": [],
        "errors": [],
        "status": "pending",
    }


def build_graph():
    """Build and compile the initial research workflow graph."""
    builder = StateGraph(ResearchState)

    builder.add_node("initialize", initialize_state)

    builder.add_edge(START, "initialize")
    builder.add_edge("initialize", END)

    return builder.compile()
