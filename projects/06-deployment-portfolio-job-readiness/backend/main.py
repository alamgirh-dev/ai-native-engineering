"""FastAPI application entry point for the Phase 6 RAG platform."""

from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel, Field, constr

from backend.agents.evidence_analyzer import analyze_evidence
from backend.agents.query_planner import plan_research_question
from backend.agents.validation_agent import validate_evidence_analysis
from backend.database import hybrid_search, initialize_database
from backend.ingestion import (
    EMBEDDING_MODEL,
    EMBEDDING_TIMEOUT_SECONDS,
    OLLAMA_BASE_URL,
    ingest_text,
)
from backend.ollama_client import embed_text
from backend.workflow import run_evidence_workflow

NonEmptyString = constr(strip_whitespace=True, min_length=1)


class QueryPlanRequest(BaseModel):
    question: NonEmptyString


class QueryPlanResponse(BaseModel):
    query_plan: str


class EvidenceAnalysisRequest(BaseModel):
    research_question: NonEmptyString
    retrieved_evidence: NonEmptyString


class EvidenceAnalysisResponse(BaseModel):
    analysis: str


class EvidenceValidationRequest(BaseModel):
    research_question: NonEmptyString
    retrieved_evidence: NonEmptyString
    generated_analysis: NonEmptyString


class EvidenceValidationResponse(BaseModel):
    validation_report: str


class EvidenceWorkflowRequest(BaseModel):
    research_question: NonEmptyString
    retrieved_evidence: NonEmptyString


class EvidenceWorkflowResponse(BaseModel):
    generated_analysis: str
    validation_report: str


class DocumentIngestionRequest(BaseModel):
    source: NonEmptyString
    content: NonEmptyString
    metadata: dict[str, Any] = Field(default_factory=dict)


class DocumentIngestionResponse(BaseModel):
    source: str
    chunks_stored: int


class RetrievalRequest(BaseModel):
    query: NonEmptyString
    limit: int = Field(default=5, ge=1, le=50)


class RetrievedChunk(BaseModel):
    id: int
    source: str
    chunk_index: int
    content: str
    metadata: dict[str, Any]
    score: float


class RetrievalResponse(BaseModel):
    results: list[RetrievedChunk]


class RAGQueryRequest(BaseModel):
    question: NonEmptyString
    limit: int = Field(default=5, ge=1, le=50)


class RAGQueryResponse(BaseModel):
    query_plan: str
    retrieved_evidence: list[RetrievedChunk]
    generated_analysis: str
    validation_report: str


def _retrieve_documents(
    query: str,
    limit: int,
) -> list[dict[str, Any]]:
    """Generate query embedding and perform hybrid retrieval."""

    initialize_database()

    query_embedding = embed_text(
        query,
        base_url=OLLAMA_BASE_URL,
        model=EMBEDDING_MODEL,
        timeout_seconds=EMBEDDING_TIMEOUT_SECONDS,
    )

    return hybrid_search(
        query=query,
        query_embedding=query_embedding,
        limit=limit,
    )


app = FastAPI(
    title="Production-Ready Multi-Agent RAG Platform",
)


@app.get("/health", tags=["Health"])
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post(
    "/agents/query-plan",
    response_model=QueryPlanResponse,
    tags=["Agents"],
)
def create_query_plan(
    request: QueryPlanRequest,
) -> QueryPlanResponse:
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
    report = validate_evidence_analysis(
        research_question=request.research_question,
        retrieved_evidence=request.retrieved_evidence,
        generated_analysis=request.generated_analysis,
    )
    return EvidenceValidationResponse(validation_report=report)


@app.post(
    "/agents/evidence-workflow",
    response_model=EvidenceWorkflowResponse,
    tags=["Workflow"],
)
def execute_evidence_workflow(
    request: EvidenceWorkflowRequest,
) -> EvidenceWorkflowResponse:
    result = run_evidence_workflow(
        research_question=request.research_question,
        retrieved_evidence=request.retrieved_evidence,
    )
    return EvidenceWorkflowResponse(
        generated_analysis=result["generated_analysis"],
        validation_report=result["validation_report"],
    )


@app.post(
    "/documents/ingest",
    response_model=DocumentIngestionResponse,
    tags=["Documents"],
)
def ingest_document(
    request: DocumentIngestionRequest,
) -> DocumentIngestionResponse:
    result = ingest_text(
        source=request.source,
        text=request.content,
        metadata=request.metadata,
    )
    return DocumentIngestionResponse(**result)


@app.post(
    "/retrieval/search",
    response_model=RetrievalResponse,
    tags=["Retrieval"],
)
def search_documents(
    request: RetrievalRequest,
) -> RetrievalResponse:
    results = _retrieve_documents(
        query=request.query,
        limit=request.limit,
    )
    return RetrievalResponse(results=results)


@app.post(
    "/rag/query",
    response_model=RAGQueryResponse,
    tags=["RAG"],
)
def execute_rag_query(
    request: RAGQueryRequest,
) -> RAGQueryResponse:
    query_plan = plan_research_question(request.question)

    results = _retrieve_documents(
        query=request.question,
        limit=request.limit,
    )

    if not results:
        return RAGQueryResponse(
            query_plan=query_plan,
            retrieved_evidence=[],
            generated_analysis=(
                "Insufficient evidence: no matching documents were retrieved."
            ),
            validation_report=(
                "Validation was not performed because no evidence was retrieved."
            ),
        )

    evidence_text = "\n\n".join(
        (f"Source: {item['source']} | Chunk: {item['chunk_index']}\n{item['content']}")
        for item in results
    )

    workflow_result = run_evidence_workflow(
        research_question=request.question,
        retrieved_evidence=evidence_text,
    )

    return RAGQueryResponse(
        query_plan=query_plan,
        retrieved_evidence=results,
        generated_analysis=workflow_result["generated_analysis"],
        validation_report=workflow_result["validation_report"],
    )
