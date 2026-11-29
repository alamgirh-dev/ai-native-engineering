
"""FastAPI application for the Multi-Agent Research Assistant."""

from uuid import uuid4

from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field, model_validator

from research_assistant.graph.builder import build_graph
from research_assistant.schemas.state import (
    ErrorRecord,
    FinalReport,
    ResearchTask,
)


class ResearchRequest(BaseModel):
    """Input schema for a research request."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    research_question: str = Field(min_length=1)
    research_tasks: list[ResearchTask] = Field(min_length=1)
    session_id: str | None = None

    @model_validator(mode="after")
    def validate_task_ids(self):
        task_ids = [task.task_id for task in self.research_tasks]

        if len(task_ids) != len(set(task_ids)):
            raise ValueError("Research task IDs must be unique.")

        return self


class ResearchResponse(BaseModel):
    """Response returned after research execution."""

    session_id: str
    status: str
    final_report: FinalReport
    errors: list[ErrorRecord] = Field(default_factory=list)


app = FastAPI(
    title="Multi-Agent Research Assistant",
    description="A four-agent research workflow powered by LangGraph.",
    version="0.1.0",
)

research_graph = build_graph()


@app.get("/health")
async def health_check():
    """Check whether the API is running."""
    return {"status": "healthy"}


@app.post("/research", response_model=ResearchResponse)
async def run_research(request: ResearchRequest):
    """Execute the multi-agent research workflow."""

    session_id = request.session_id or str(uuid4())

    result = await research_graph.ainvoke(
        {
            "research_question": request.research_question,
            "session_id": session_id,
            "research_tasks": request.research_tasks,
        }
    )

    return ResearchResponse(
        session_id=session_id,
        status=result["status"],
        final_report=result["final_report"],
        errors=result.get("errors", []),
    )
