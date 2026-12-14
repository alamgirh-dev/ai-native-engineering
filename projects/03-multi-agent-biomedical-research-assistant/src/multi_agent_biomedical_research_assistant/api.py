"""FastAPI backend for the Multi-Agent Biomedical Research Assistant."""

import threading
from typing import Any
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from multi_agent_biomedical_research_assistant.pipeline import (
    configured_model,
    run_research,
)

app = FastAPI(title="Multi-Agent Biomedical Research Assistant", version="0.1.0")

# Local CPU inference can only serve one run at a time.
_run_lock = threading.Lock()


class ResearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    question: str | None = Field(default=None, min_length=1, max_length=2000)
    run_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]{1,64}$")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "healthy", "model": configured_model()}


@app.post("/research")
def research(request: ResearchRequest) -> Any:
    """Run the workflow. Send a previous run_id to resume it."""
    if not _run_lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="Another research run is in progress.")

    try:
        outcome = run_research(request.run_id or uuid4().hex, request.question)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    finally:
        _run_lock.release()

    state = outcome.pop("state")
    body = {
        **outcome,
        "retrieved_pmids": [a["pmid"] for a in state.get("retrieved_evidence", [])],
        "summary": state.get("summary"),
        "final_answer": state.get("final_answer"),
    }

    return JSONResponse(body, status_code=200 if body["status"] == "completed" else 502)
