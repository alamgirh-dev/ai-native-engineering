"""LangGraph workflow for evidence analysis and validation."""

from typing import NotRequired, TypedDict

from langgraph.graph import END, START, StateGraph

from backend.agents.evidence_analyzer import analyze_evidence
from backend.agents.validation_agent import validate_evidence_analysis


class EvidenceWorkflowState(TypedDict):
    """Shared state passed between workflow nodes."""

    research_question: str
    retrieved_evidence: str
    generated_analysis: NotRequired[str]
    validation_report: NotRequired[str]


def evidence_analysis_node(
    state: EvidenceWorkflowState,
) -> dict[str, str]:
    """Analyze the evidence supplied to the workflow."""

    analysis = analyze_evidence(
        research_question=state["research_question"],
        retrieved_evidence=state["retrieved_evidence"],
    )

    return {"generated_analysis": analysis}


def evidence_validation_node(
    state: EvidenceWorkflowState,
) -> dict[str, str]:
    """Validate the generated analysis against supplied evidence."""

    validation_report = validate_evidence_analysis(
        research_question=state["research_question"],
        retrieved_evidence=state["retrieved_evidence"],
        generated_analysis=state["generated_analysis"],
    )

    return {"validation_report": validation_report}


def build_evidence_workflow():
    """Build the sequential evidence analysis and validation graph."""

    graph = StateGraph(EvidenceWorkflowState)

    graph.add_node("evidence_analysis", evidence_analysis_node)
    graph.add_node("evidence_validation", evidence_validation_node)

    graph.add_edge(START, "evidence_analysis")
    graph.add_edge("evidence_analysis", "evidence_validation")
    graph.add_edge("evidence_validation", END)

    return graph.compile()


evidence_workflow = build_evidence_workflow()


def run_evidence_workflow(
    research_question: str,
    retrieved_evidence: str,
) -> dict[str, str]:
    """Execute the evidence analysis and validation workflow."""

    return evidence_workflow.invoke(
        {
            "research_question": research_question,
            "retrieved_evidence": retrieved_evidence,
        }
    )
