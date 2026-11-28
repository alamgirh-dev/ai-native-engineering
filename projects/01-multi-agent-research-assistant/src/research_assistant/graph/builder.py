
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from research_assistant.schemas.state import (
    ResearchPlan,
    ResearchState,
    ResearchTask,
    ReviewDecision,
    TaskOutcome,
)


class ResearcherInput(TypedDict):
    """Input received by an individual researcher worker."""

    task: ResearchTask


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


def planner_node(state: ResearchState) -> dict:
    """Validate the research tasks before dispatching workers."""
    tasks = state.get("research_tasks", [])

    if not tasks:
        return {"status": "pending"}

    plan = ResearchPlan(
        planning_summary="Validated research tasks for parallel execution.",
        tasks=tasks,
    )

    return {
        "research_tasks": plan.tasks,
        "status": "researching",
    }


def dispatch_research_tasks(state: ResearchState) -> list[Send] | str:
    """Create one parallel researcher execution for each task."""
    tasks = state.get("research_tasks", [])

    if not tasks:
        return END

    return [
        Send("researcher", {"task": task})
        for task in tasks
    ]


def researcher_node(state: ResearcherInput) -> dict:
    """Execute one research task using a temporary mock implementation."""
    task = state["task"]

    outcome = TaskOutcome(
        task_id=task.task_id,
        status="partial",
        evidence_count=0,
        summary="Mock researcher executed; source retrieval is not implemented yet.",
    )

    return {"task_outcomes": [outcome]}


def reviewer_node(state: ResearchState) -> dict:
    """Evaluate researcher outcomes and recommend follow-up tasks."""
    tasks = state.get("research_tasks", [])
    outcomes = {
        outcome.task_id: outcome
        for outcome in state.get("task_outcomes", [])
    }

    gaps: list[str] = []
    recommended_tasks: list[ResearchTask] = []

    research_cycle = state.get("research_cycle", 0)
    max_cycles = state.get("max_research_cycles", 2)
    next_cycle = research_cycle + 1

    for task in tasks:
        outcome = outcomes.get(task.task_id)

        if outcome is not None and (
            outcome.status == "completed" and outcome.evidence_count > 0
        ):
            continue

        if outcome is None:
            gaps.append(f"No outcome was returned for task: {task.task_id}")
        elif outcome.evidence_count == 0:
            gaps.append(f"No evidence was collected for task: {task.task_id}")
        else:
            gaps.append(f"Task did not complete successfully: {task.task_id}")

        if research_cycle < max_cycles:
            recommended_tasks.append(
                ResearchTask(
                    task_id=f"{task.task_id}_followup_{next_cycle}",
                    topic=task.topic,
                    instructions=(
                        f"Continue the research task: {task.instructions} "
                        "Address the evidence gap identified by the reviewer."
                    ),
                    expected_output=task.expected_output,
                    priority=task.priority,
                )
            )

    sufficient = not gaps

    decision = ReviewDecision(
        sufficient=sufficient,
        needs_more_research=not sufficient,
        gaps=gaps,
        contradictions=[],
        feedback=(
            "Research evidence is sufficient."
            if sufficient
            else (
                "Maximum research cycles reached; unresolved gaps remain."
                if research_cycle >= max_cycles
                else "Additional research is needed to address the identified gaps."
            )
        ),
        recommended_next_tasks=recommended_tasks,
    )

    return {
        "review_decision": decision,
        "review_history": [decision],
        "status": "reviewing",
    }


def route_after_review(state: ResearchState) -> str:
    """Continue only when more research is needed and cycles remain."""
    decision = state.get("review_decision")

    if decision is None:
        return END

    research_cycle = state.get("research_cycle", 0)
    max_cycles = state.get("max_research_cycles", 2)

    if decision.needs_more_research and research_cycle < max_cycles:
        return "prepare_followup"

    return END


def prepare_followup(state: ResearchState) -> dict:
    """Prepare the next bounded research cycle."""
    decision = state["review_decision"]

    return {
        "research_tasks": decision.recommended_next_tasks,
        "research_cycle": state.get("research_cycle", 0) + 1,
        "status": "researching",
    }


def build_graph():
    """Build and compile the bounded parallel research workflow."""
    builder = StateGraph(ResearchState)

    builder.add_node("initialize", initialize_state)
    builder.add_node("planner", planner_node)
    builder.add_node("researcher", researcher_node)
    builder.add_node("reviewer", reviewer_node)
    builder.add_node("prepare_followup", prepare_followup)

    builder.add_edge(START, "initialize")
    builder.add_edge("initialize", "planner")

    builder.add_conditional_edges(
        "planner",
        dispatch_research_tasks,
    )

    builder.add_edge("researcher", "reviewer")

    builder.add_conditional_edges(
        "reviewer",
        route_after_review,
    )

    builder.add_conditional_edges(
        "prepare_followup",
        dispatch_research_tasks,
    )

    return builder.compile()
