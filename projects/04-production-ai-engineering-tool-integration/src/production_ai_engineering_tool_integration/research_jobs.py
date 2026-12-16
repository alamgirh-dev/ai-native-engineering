import time
from typing import Annotated, Any

from arq import create_pool
from arq.connections import RedisSettings
from arq.jobs import Job, JobStatus
from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field, ValidationError
from redis.exceptions import RedisError

from .auth import get_current_user
from .models import User
from .settings import get_settings

router = APIRouter(prefix="/research", tags=["research"])
JOB_RATE_LIMIT_PER_MINUTE = 10
JOB_RATE_WINDOW_SECONDS = 60


class ResearchJobRequest(BaseModel):
    query: str = Field(min_length=1, max_length=200)


class StoredResearchJobResult(BaseModel):
    works: list[dict[str, Any]]
    summary: str | None
    summary_error: str | None
    prompt_tokens: int | None
    completion_tokens: int | None
    latency_ms: float | None


class ResearchJobResponse(BaseModel):
    job_id: str
    status: str
    result: list[dict[str, Any]] | None = None
    error: str | None = None
    summary: str | None = None
    summary_error: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    latency_ms: float | None = None


async def _create_redis_pool():
    try:
        return await create_pool(RedisSettings.from_dsn(get_settings().redis_url))
    except RedisError as error:
        raise HTTPException(
            status_code=503,
            detail="job queue unavailable",
        ) from error


@router.post("/jobs", response_model=ResearchJobResponse, status_code=status.HTTP_202_ACCEPTED)
async def enqueue_crossref_search(
    request: ResearchJobRequest,
    current_user: Annotated[User, Depends(get_current_user)],
) -> ResearchJobResponse:
    query = request.query.strip()
    if not query:
        raise HTTPException(status_code=422, detail="query must not be empty")

    redis = await _create_redis_pool()
    try:
        try:
            rate_window = int(time.time() // JOB_RATE_WINDOW_SECONDS)
            rate_key = f"phase4:jobs:rate:{current_user.id}:{rate_window}"
            request_count = await redis.incr(rate_key)
            if request_count == 1:
                await redis.expire(rate_key, JOB_RATE_WINDOW_SECONDS)
        except RedisError as error:
            raise HTTPException(
                status_code=503,
                detail="job queue unavailable",
            ) from error

        if request_count > JOB_RATE_LIMIT_PER_MINUTE:
            raise HTTPException(
                status_code=429,
                detail="job submission rate limit exceeded",
            )

        try:
            job = await redis.enqueue_job(
                "search_crossref_job",
                query,
                str(current_user.id),
            )
        except RedisError as error:
            raise HTTPException(
                status_code=503,
                detail="job queue unavailable",
            ) from error

        if job is None:
            raise HTTPException(status_code=503, detail="could not enqueue research job")
        return ResearchJobResponse(job_id=job.job_id, status="queued")
    finally:
        await redis.aclose()


@router.get("/jobs/{job_id}", response_model=ResearchJobResponse)
async def get_crossref_search_job(
    job_id: str,
    current_user: Annotated[User, Depends(get_current_user)],
) -> ResearchJobResponse:
    redis = await _create_redis_pool()
    try:
        job = Job(job_id, redis)
        try:
            job_status = await job.status()
            info = await job.info()
        except RedisError as error:
            raise HTTPException(
                status_code=503,
                detail="job queue unavailable",
            ) from error

        if (
            job_status is JobStatus.not_found
            or info is None
            or info.function != "search_crossref_job"
            or len(info.args) != 2
            or info.args[1] != str(current_user.id)
        ):
            raise HTTPException(status_code=404, detail="research job not found")

        if job_status is JobStatus.complete:
            try:
                result_info = await job.result_info()
            except RedisError as error:
                raise HTTPException(
                    status_code=503,
                    detail="job queue unavailable",
                ) from error

            if result_info is None:
                raise HTTPException(status_code=404, detail="research result expired")
            if not result_info.success:
                return ResearchJobResponse(
                    job_id=job_id,
                    status="failed",
                    error="Crossref search failed",
                )
            if isinstance(result_info.result, list):
                return ResearchJobResponse(
                    job_id=job_id,
                    status="complete",
                    result=result_info.result,
                    summary_error="Summary unavailable for this earlier job.",
                )

            try:
                stored_result = StoredResearchJobResult.model_validate(result_info.result)
            except ValidationError as error:
                raise HTTPException(
                    status_code=503,
                    detail="invalid research job result",
                ) from error

            return ResearchJobResponse(
                job_id=job_id,
                status="complete",
                result=stored_result.works,
                summary=stored_result.summary,
                summary_error=stored_result.summary_error,
                prompt_tokens=stored_result.prompt_tokens,
                completion_tokens=stored_result.completion_tokens,
                latency_ms=stored_result.latency_ms,
            )
        return ResearchJobResponse(job_id=job_id, status=job_status.value)
    finally:
        await redis.aclose()
