"""FastAPI application entry point."""

from fastapi import FastAPI
from pydantic import BaseModel, constr

from backend.agents.evidence_analyzer import analyze_evidence
from backend.agents.query_planner import plan_research_question
from backend.agents.validation_agent import validate_evidence_analysis

NonEmptyString = constr(strip_whitespace=True, min_length=1)


class QueryPlanRequest(BaseModel):
    """Request model for research query planning."""

    question: NonEmptyString


class QueryPlanResponse(BaseModel):
    """Response model for research query planning."""

    query_plan: str


class EvidenceAnalysisRequest(BaseModel):
    """Request model for evidence analysis."""

    research_question: NonEmptyString
    retrieved_evidence: NonEmptyString


class EvidenceAnalysisResponse(BaseModel):
    """Response model for evidence analysis."""

    analysis: str


class EvidenceValidationRequest(BaseModel):
    """Request model for evidence validation."""

    research_question: NonEmptyString
    retrieved_evidence: NonEmptyString
    generated_analysis: NonEmptyString


class EvidenceValidationResponse(BaseModel):
    """Response model for evidence validation."""

    validation_report: str


app = FastAPI(
    title="Production-Ready Multi-Agent RAG Platform",
)


@app.get("/health", tags=["Health"])
def health() -> dict[str, str]:
    """Return the application health status."""

    return {"status": "ok"}


@app.post(
    "/agents/query-plan",
    response_model=QueryPlanResponse,
    tags=["Agents"],
)
def create_query_plan(
    request: QueryPlanRequest,
) -> QueryPlanResponse:
    """Generate a structured research query plan."""

    query_plan = plan_research_question(request.question)

    return QueryPlanResponse(query_plan=query_plan)


@app.post(
    "/agents/evidence-analysis",
    response_model=EvidenceAnalysisResponse,
    tags=["Agents"],
)
def create_evidence_analysis(
    request: EvidenceAnalysisRequest,
) -> EvidenceAnalysisResponse:
    """Analyze evidence supplied by the API caller."""

    analysis = analyze_evidence(
        research_question=request.research_question,
        retrieved_evidence=request.retrieved_evidence,
    )

    return EvidenceAnalysisResponse(analysis=analysis)


@app.post(
    "/agents/evidence-validation",
    response_model=EvidenceValidationResponse,
    tags=["Agents"],
)
def create_evidence_validation(
    request: EvidenceValidationRequest,
) -> EvidenceValidationResponse:
    """Validate generated analysis against supplied evidence."""

    validation_report = validate_evidence_analysis(
        research_question=request.research_question,
        retrieved_evidence=request.retrieved_evidence,
        generated_analysis=request.generated_analysis,
    )

    return EvidenceValidationResponse(
        validation_report=validation_report,
    )
