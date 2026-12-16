import asyncio
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest
from arq.jobs import JobStatus
from arq.worker import Retry
from fastapi.testclient import TestClient
from redis.exceptions import RedisError

from production_ai_engineering_tool_integration import jobs, research_jobs
from production_ai_engineering_tool_integration.auth import get_current_user
from production_ai_engineering_tool_integration.main import app
from production_ai_engineering_tool_integration.models import User


class FakePool:
    def __init__(self) -> None:
        self.enqueued: tuple[str, str, str] | None = None
        self.error: RedisError | None = None
        self.closed = False
        self.rate_count = 0

    async def incr(self, _key: str) -> int:
        self.rate_count += 1
        return self.rate_count

    async def expire(self, _key: str, _seconds: int) -> bool:
        return True

    async def enqueue_job(self, function: str, query: str, user_id: str):
        if self.error is not None:
            raise self.error
        self.enqueued = (function, query, user_id)
        return SimpleNamespace(job_id="job-123")

    async def aclose(self) -> None:
        self.closed = True


@pytest.fixture
def job_client():
    user = User(
        id=uuid4(),
        email="researcher@example.com",
        password_hash="test",
    )
    original_overrides = app.dependency_overrides.copy()
    app.dependency_overrides[get_current_user] = lambda: user

    try:
        with TestClient(app) as client:
            yield client, user
    finally:
        app.dependency_overrides.clear()
        app.dependency_overrides.update(original_overrides)


def patch_queue(monkeypatch, pool: FakePool) -> None:
    monkeypatch.setattr(
        research_jobs,
        "get_settings",
        lambda: SimpleNamespace(redis_url="redis://127.0.0.1:6379/0"),
    )

    async def fake_create_pool(_settings):
        return pool

    monkeypatch.setattr(research_jobs, "create_pool", fake_create_pool)


def test_enqueue_crossref_search(job_client, monkeypatch) -> None:
    client, user = job_client
    pool = FakePool()
    patch_queue(monkeypatch, pool)

    response = client.post("/research/jobs", json={"query": "AI engineering"})

    assert response.status_code == 202
    assert response.json() == {
        "job_id": "job-123",
        "status": "queued",
        "result": None,
        "error": None,
        "summary": None,
        "summary_error": None,
        "prompt_tokens": None,
        "completion_tokens": None,
        "latency_ms": None,
    }
    assert pool.enqueued == ("search_crossref_job", "AI engineering", str(user.id))
    assert pool.closed


def test_enqueue_returns_service_unavailable_when_queue_fails(
    job_client,
    monkeypatch,
) -> None:
    client, _ = job_client
    pool = FakePool()
    pool.error = RedisError("simulated queue outage")
    patch_queue(monkeypatch, pool)

    response = client.post("/research/jobs", json={"query": "AI engineering"})

    assert response.status_code == 503
    assert response.json() == {"detail": "job queue unavailable"}
    assert pool.closed


def test_job_status_returns_result_for_own_job(job_client, monkeypatch) -> None:
    client, user = job_client
    pool = FakePool()
    patch_queue(monkeypatch, pool)

    class StubJob:
        def __init__(self, job_id, redis) -> None:
            assert job_id == "job-123"
            assert redis is pool

        async def status(self):
            return JobStatus.complete

        async def info(self):
            return SimpleNamespace(
                function="search_crossref_job",
                args=("AI engineering", str(user.id)),
            )

        async def result_info(self):
            return SimpleNamespace(
                success=True,
                result={
                    "works": [{"title": "AI Engineering"}],
                    "summary": "AI engineering papers found.",
                    "summary_error": None,
                    "prompt_tokens": 120,
                    "completion_tokens": 9,
                    "latency_ms": 15.5,
                },
            )

    monkeypatch.setattr(research_jobs, "Job", StubJob)

    response = client.get("/research/jobs/job-123")

    assert response.status_code == 200
    assert response.json() == {
        "job_id": "job-123",
        "status": "complete",
        "result": [{"title": "AI Engineering"}],
        "error": None,
        "summary": "AI engineering papers found.",
        "summary_error": None,
        "prompt_tokens": 120,
        "completion_tokens": 9,
        "latency_ms": 15.5,
    }
    assert pool.closed


def test_job_status_hides_another_users_job(job_client, monkeypatch) -> None:
    client, _ = job_client
    pool = FakePool()
    patch_queue(monkeypatch, pool)

    class StubJob:
        def __init__(self, job_id, redis) -> None:
            pass

        async def status(self):
            return JobStatus.queued

        async def info(self):
            return SimpleNamespace(
                function="search_crossref_job",
                args=("AI engineering", str(uuid4())),
            )

    monkeypatch.setattr(research_jobs, "Job", StubJob)

    response = client.get("/research/jobs/job-123")

    assert response.status_code == 404
    assert response.json() == {"detail": "research job not found"}
    assert pool.closed


def test_worker_uses_user_scoped_redis_and_retries_transient_errors(
    monkeypatch,
) -> None:
    redis_client = object()
    captured: dict[str, object] = {}

    async def fake_search(query: str, *, user_id: str, redis_client):
        captured.update(
            query=query,
            user_id=user_id,
            redis_client=redis_client,
        )
        return [{"title": "AI Engineering"}]

    monkeypatch.setattr(jobs, "search_works", fake_search)

    async def fake_summarize(_works):
        return {
            "summary": "AI engineering papers found.",
            "prompt_tokens": 20,
            "completion_tokens": 7,
            "latency_ms": 5.0,
        }

    monkeypatch.setattr(jobs, "summarize_works", fake_summarize)

    result = asyncio.run(
        jobs.search_crossref_job(
            {"redis": redis_client},
            "AI engineering",
            "user-1",
        )
    )

    assert result["works"] == [{"title": "AI Engineering"}]
    assert result["summary"] == "AI engineering papers found."
    assert result["summary_error"] is None
    assert result["prompt_tokens"] == 20
    assert result["completion_tokens"] == 7
    assert result["latency_ms"] >= 0
    assert captured == {
        "query": "AI engineering",
        "user_id": "user-1",
        "redis_client": redis_client,
    }

    async def fail_search(query: str, *, user_id: str, redis_client):
        raise httpx.ReadTimeout("simulated timeout")

    monkeypatch.setattr(jobs, "search_works", fail_search)

    with pytest.raises(Retry):
        asyncio.run(
            jobs.search_crossref_job(
                {"redis": redis_client},
                "AI engineering",
                "user-1",
            )
        )
