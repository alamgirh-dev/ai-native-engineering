from typing import TypedDict

import httpx
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from pydantic import ValidationError

from research_assistant.agents.analysis import analyze_evidence
from research_assistant.agents.verification import verify_analysis
from research_assistant.schemas.state import (
    ErrorRecord,
    FinalReport,
    ResearchPlan,
    ResearchState,
    ResearchTask,
    ReviewDecision,
    TaskOutcome,
)
from research_assistant.tools.retrieval import build_evidence_records
from research_assistant.tools.tavily import TavilySearchClient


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
        return "synthesizer"

    return [
        Send("researcher", {"task": task})
        for task in tasks
    ]



async def researcher_node(state: ResearcherInput) -> dict:
    """Execute a research task using Tavily and create evidence records."""
    task = state["task"]

    query = (
        f"{task.topic}. "
        f"Research focus: {task.instructions}. "
        f"Expected output: {task.expected_output}"
    )

    try:
        client = TavilySearchClient()

        results = await client.search(
            query=query,
            max_results=5,
            search_depth="basic",
        )

        evidence_records = build_evidence_records(
            task=task,
            results=results,
        )

        evidence_count = len(evidence_records)

        outcome = TaskOutcome(
            task_id=task.task_id,
            status="completed" if evidence_count > 0 else "partial",
            evidence_count=evidence_count,
            summary=(
                f"Collected {evidence_count} evidence records "
                "from Tavily search."
                if evidence_count > 0
                else "Tavily search returned no usable evidence."
            ),
        )

        return {
            "evidence": evidence_records,
            "task_outcomes": [outcome],
        }

    except (httpx.HTTPError, ValidationError, ValueError) as exc:
        retryable = isinstance(exc, httpx.TransportError)

        if isinstance(exc, httpx.HTTPStatusError):
            status_code = exc.response.status_code
            retryable = (
                status_code in (408, 425, 429)
                or status_code >= 500
            )

        error = ErrorRecord(
            node="researcher",
            error_type=type(exc).__name__,
            message=str(exc)[:500] or "Research execution failed.",
            retryable=retryable,
            attempt=1,
        )

        outcome = TaskOutcome(
            task_id=task.task_id,
            status="failed",
            evidence_count=0,
            summary="Research failed; an error record was created.",
        )

        return {
            "task_outcomes": [outcome],
            "errors": [error],
        }




async def reviewer_node(state: ResearchState) -> dict:
    """Combine research outcome review with evidence-based verification."""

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

    # Preserve the existing deterministic research outcome checks.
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
            gaps.append(
                f"Task did not complete successfully: {task.task_id}"
            )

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

    # Run the Verification Agent against the Analysis Agent's output.
    analysis_result = state.get("analysis_result")

    if analysis_result is None:
        verification_decision = ReviewDecision(
            sufficient=False,
            needs_more_research=True,
            gaps=["Analysis result is missing; verification could not proceed."],
            contradictions=[],
            feedback="Verification requires an Analysis Agent result.",
            recommended_next_tasks=[],
        )
    else:
        verification_decision = await verify_analysis(
            analysis_result,
            state.get("evidence", []),
        )

    # Combine operational gaps and verification findings.
    combined_gaps = list(
        dict.fromkeys(gaps + verification_decision.gaps)
    )

    # Preserve follow-up tasks from both review responsibilities.
    all_recommended_tasks = (
        recommended_tasks
        + verification_decision.recommended_next_tasks
    )

    unique_tasks = {
        task.task_id: task
        for task in all_recommended_tasks
    }

    combined_recommended_tasks = list(unique_tasks.values())

    sufficient = (
        not combined_gaps
        and verification_decision.sufficient
    )

    needs_more_research = not sufficient

    if sufficient:
        feedback = "Research outcomes and evidence verification are sufficient."
    elif research_cycle >= max_cycles:
        feedback = (
            "Maximum research cycles reached; unresolved gaps remain. "
            + verification_decision.feedback
        )
    else:
        feedback = (
            "Additional research or verification is needed. "
            + verification_decision.feedback
        )

    decision = ReviewDecision(
        sufficient=sufficient,
        needs_more_research=needs_more_research,
        gaps=combined_gaps,
        contradictions=verification_decision.contradictions,
        feedback=feedback,
        recommended_next_tasks=combined_recommended_tasks,
    )

    return {
        "review_decision": decision,
        "review_history": [decision],
        "status": "reviewing",
    }


def route_after_review(state: ResearchState) -> str:
    """Continue research when needed; otherwise synthesize the report."""
    decision = state.get("review_decision")

    if decision is None:
        return "synthesizer"

    research_cycle = state.get("research_cycle", 0)
    max_cycles = state.get("max_research_cycles", 2)

    if decision.needs_more_research and research_cycle < max_cycles:
        return "prepare_followup"

    return "synthesizer"


def prepare_followup(state: ResearchState) -> dict:
    """Prepare the next bounded research cycle."""
    decision = state["review_decision"]

    return {
        "research_tasks": decision.recommended_next_tasks,
        "research_cycle": state.get("research_cycle", 0) + 1,
        "status": "researching",
    }


def validate_evidence_integrity(evidence_records) -> None:
    """Validate source and citation identity across evidence records."""
    seen_evidence_ids: set[str] = set()
    source_signatures: dict[str, tuple] = {}
    citation_signatures: dict[str, tuple] = {}

    for record in evidence_records:
        if record.evidence_id in seen_evidence_ids:
            raise ValueError(
                f"Duplicate evidence ID found in research state: "
                f"{record.evidence_id}"
            )

        seen_evidence_ids.add(record.evidence_id)

        source_by_id = {
            source.source_id: source
            for source in record.sources
        }

        for source in record.sources:
            source_signature = (
                source.title,
                str(source.url),
                source.publisher,
                source.published_at,
            )

            existing_source = source_signatures.get(source.source_id)

            if (
                existing_source is not None
                and existing_source != source_signature
            ):
                raise ValueError(
                    f"Conflicting source metadata found for source ID: "
                    f"{source.source_id}"
                )

            source_signatures[source.source_id] = source_signature

        for citation in record.citations:
            source = source_by_id.get(citation.source_id)

            if source is None:
                raise ValueError(
                    f"Citation {citation.citation_id} references "
                    f"missing source: {citation.source_id}"
                )

            citation_signature = (
                citation.source_id,
                source_signatures[citation.source_id],
                citation.locator,
                citation.quoted_text,
            )

            existing_citation = citation_signatures.get(
                citation.citation_id
            )

            if (
                existing_citation is not None
                and existing_citation != citation_signature
            ):
                raise ValueError(
                    f"Conflicting citation details found for citation ID: "
                    f"{citation.citation_id}"
                )

            citation_signatures[citation.citation_id] = citation_signature


async def analysis_node(state: ResearchState) -> dict:
    """Analyze the evidence collected by research workers."""

    result = await analyze_evidence(state.get("evidence", []))

    return {
        "analysis_result": result,
    }



def synthesizer_node(state: ResearchState) -> dict:
    """Create a deterministic, evidence-grounded final research report."""

    research_question = state["research_question"]
    evidence_records = state.get("evidence", [])
    analysis_result = state.get("analysis_result")

    validate_evidence_integrity(evidence_records)

    review_decision = state.get("review_decision")
    task_outcomes = state.get("task_outcomes", [])

    evidence_ids: list[str] = []
    citation_ids: list[str] = []
    citation_sources: dict[str, str] = {}
    report_sections: list[str] = []
    limitations: list[str] = []

    available_evidence_ids = {
        record.evidence_id for record in evidence_records
    }

    # Include the Analysis Agent's results after validating evidence references.
    if analysis_result is not None:
        report_sections.extend(
            [
                "## Analysis Summary",
                analysis_result.summary,
                "## Analysis Findings",
            ]
        )

        for finding in analysis_result.findings:
            if not finding.supporting_evidence_ids:
                raise ValueError(
                    f"Finding '{finding.finding_id}' has no supporting evidence."
                )

            unknown_ids = (
                set(finding.supporting_evidence_ids)
                - available_evidence_ids
            )

            if unknown_ids:
                raise ValueError(
                    f"Finding '{finding.finding_id}' references "
                    f"unknown evidence IDs: {sorted(unknown_ids)}"
                )

            supporting_ids = ", ".join(
                finding.supporting_evidence_ids
            )

            report_sections.append(
                f"### {finding.finding_id}: {finding.statement}\n"
                f"{finding.explanation}\n"
                f"Supporting Evidence: {supporting_ids}"
            )

        limitations.extend(analysis_result.limitations)

        if not analysis_result.findings:
            report_sections.append(
                "No structured findings were produced by the Analysis Agent."
            )

    evidence_ids = []
    seen_evidence_ids: set[str] = set()

    for record in evidence_records:
        if record.evidence_id in seen_evidence_ids:
            raise ValueError(
                f"Duplicate evidence ID found in research state: "
                f"{record.evidence_id}"
            )

        seen_evidence_ids.add(record.evidence_id)
        evidence_ids.append(record.evidence_id)

        report_sections.append(
            f"### Evidence: {record.evidence_id}\n{record.content}"
        )

        source_by_id = {
            source.source_id: source
            for source in record.sources
        }

        record_citations: list[str] = []

        for citation in record.citations:
            source = source_by_id[citation.source_id]

            if citation.citation_id not in citation_sources:
                citation_ids.append(citation.citation_id)
                citation_sources[citation.citation_id] = (
                    f"{source.title} — {source.url}"
                )

            reference = f"[{citation.citation_id}]"

            if citation.locator:
                reference += f" ({citation.locator})"

            record_citations.append(reference)

        if record_citations:
            report_sections.append(
                "Citations: " + ", ".join(record_citations)
            )
        else:
            report_sections.append(
                "Citations: No citations attached to this evidence."
            )
            limitations.append(
                f"Evidence {record.evidence_id} has no citations."
            )

    if not evidence_records:
        report_sections.append(
            "No research evidence was collected. "
            "The findings cannot be substantiated."
        )
        limitations.append(
            "No evidence was collected by the research workers."
        )

    if review_decision is not None:
        limitations.extend(review_decision.gaps)

        if review_decision.contradictions:
            limitations.append(
                "Unresolved contradictions: "
                + "; ".join(review_decision.contradictions)
            )

        if not review_decision.sufficient:
            limitations.append(
                "The reviewer did not consider the available evidence sufficient."
            )

    for outcome in task_outcomes:
        if outcome.status != "completed":
            limitations.append(
                f"Research task {outcome.task_id} finished with "
                f"status '{outcome.status}'."
            )

    if not citation_ids and evidence_records:
        limitations.append(
            "The report contains evidence without verifiable citation references."
        )

    sources_section = [
        f"[{citation_id}] {source_description}"
        for citation_id, source_description in citation_sources.items()
    ]

    content_parts = [
        "# Research Report",
        f"## Research Question\n{research_question}",
        "## Findings",
        *report_sections,
    ]

    if sources_section:
        content_parts.extend(
            [
                "## Sources",
                *sources_section,
            ]
        )

    if limitations:
        content_parts.extend(
            [
                "## Limitations and Uncertainty",
                *[
                    f"- {limitation}"
                    for limitation in dict.fromkeys(limitations)
                ],
            ]
        )
    else:
        content_parts.append(
            "## Limitations and Uncertainty\n"
            "No unresolved limitations were reported by the review stage."
        )

    report = FinalReport(
        content="\n\n".join(content_parts),
        used_evidence_ids=evidence_ids,
        used_citation_ids=citation_ids,
        limitations=list(dict.fromkeys(limitations)),
    )

    return {
        "final_report": report,
        "status": "completed",
    }


def build_graph():
    """Build and compile the bounded parallel research workflow."""
    builder = StateGraph(ResearchState)

    builder.add_node("initialize", initialize_state)
    builder.add_node("planner", planner_node)
    builder.add_node("researcher", researcher_node)
    builder.add_node("reviewer", reviewer_node)
    builder.add_node("prepare_followup", prepare_followup)
    builder.add_node("synthesizer", synthesizer_node)
    builder.add_node("analysis", analysis_node)

    builder.add_edge(START, "initialize")
    builder.add_edge("initialize", "planner")

    builder.add_conditional_edges(
        "planner",
        dispatch_research_tasks,
    )

    builder.add_edge("researcher", "analysis")
    builder.add_edge("analysis", "reviewer")

    builder.add_conditional_edges(
        "reviewer",
        route_after_review,
    )

    builder.add_conditional_edges(
        "prepare_followup",
        dispatch_research_tasks,
    )
    
    builder.add_edge("synthesizer", END)

    return builder.compile()
