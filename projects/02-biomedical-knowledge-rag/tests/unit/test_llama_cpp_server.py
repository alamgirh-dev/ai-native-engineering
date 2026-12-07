"""Unit tests for the local llama.cpp server lifecycle."""

import asyncio
import subprocess
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from biomedical_rag.retrieval.llama_cpp_server import (
    LLAMA_CPP_HEALTH_URL,
    LLAMA_CPP_MODEL_REPOSITORY,
    LlamaCppServer,
)


def run_async(coroutine):
    """Run an asynchronous test operation."""

    return asyncio.run(coroutine)


class FakeProcess:
    """Simulate an asynchronous llama-server process."""

    def __init__(self, returncode: int | None = None) -> None:
        self.returncode = returncode
        self.terminated = False
        self.killed = False
        self.wait_calls = 0

    def terminate(self) -> None:
        self.terminated = True

    def kill(self) -> None:
        self.killed = True

    async def wait(self) -> int:
        self.wait_calls += 1

        if self.returncode is None:
            self.returncode = 0

        return self.returncode


def test_health_check_returns_true_when_server_is_ready() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == LLAMA_CPP_HEALTH_URL
        return httpx.Response(200, json={"status": "ok"})

    async def scenario():
        transport = httpx.MockTransport(handler)

        async with httpx.AsyncClient(transport=transport) as client:
            return await LlamaCppServer._is_ready(client)

    assert run_async(scenario()) is True


def test_health_check_returns_false_when_server_is_not_ready() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"status": "loading"})

    async def scenario():
        transport = httpx.MockTransport(handler)

        async with httpx.AsyncClient(transport=transport) as client:
            return await LlamaCppServer._is_ready(client)

    assert run_async(scenario()) is False


def test_reuses_existing_server_without_spawning_or_stopping_it() -> None:
    server = LlamaCppServer(executable="llama-server")
    server._is_ready = AsyncMock(return_value=True)

    with patch(
        "biomedical_rag.retrieval.llama_cpp_server.asyncio.create_subprocess_exec",
        new_callable=AsyncMock,
    ) as spawn:
        run_async(server.start())
        run_async(server.stop())

    spawn.assert_not_awaited()
    assert server._process is None


def test_starts_server_with_expected_configuration_and_stops_owned_process() -> None:
    server = LlamaCppServer(executable="llama-server")
    server._is_ready = AsyncMock(side_effect=[False, True])

    process = FakeProcess()

    expected_command = (
        "llama-server",
        "--hf-repo",
        LLAMA_CPP_MODEL_REPOSITORY,
        "--reranking",
        "--pooling",
        "rank",
        "--embedding",
        "--ctx-size",
        "8192",
        "--device",
        "Vulkan0",
        "--n-gpu-layers",
        "99",
        "--host",
        "127.0.0.1",
        "--port",
        "9931",
    )

    async def scenario():
        with patch(
            "biomedical_rag.retrieval.llama_cpp_server.asyncio.create_subprocess_exec",
            new_callable=AsyncMock,
        ) as spawn:
            spawn.return_value = process

            await server.start()

            assert spawn.await_args.args == expected_command
            assert spawn.await_args.kwargs == {
                "stdin": subprocess.DEVNULL,
            }
            assert server._process is process

            await server.stop()

            spawn.assert_awaited_once()

    run_async(scenario())

    assert process.terminated is True
    assert process.wait_calls == 1
    assert server._process is None


def test_missing_executable_raises_error_when_server_is_not_running() -> None:
    server = LlamaCppServer()
    server.executable = None
    server._is_ready = AsyncMock(return_value=False)

    with pytest.raises(FileNotFoundError, match="llama-server.exe was not found"):
        run_async(server.start())

    assert server._process is None


def test_startup_timeout_stops_the_owned_process() -> None:
    server = LlamaCppServer(
        executable="llama-server",
        startup_timeout=0.001,
        poll_interval=0.01,
    )
    server._is_ready = AsyncMock(return_value=False)

    process = FakeProcess()

    async def scenario():
        with (
            patch(
                "biomedical_rag.retrieval.llama_cpp_server.asyncio.create_subprocess_exec",
                new_callable=AsyncMock,
                return_value=process,
            ),
            pytest.raises(TimeoutError, match="did not become ready"),
        ):
            await server.start()

    run_async(scenario())

    assert process.terminated is True
    assert process.wait_calls == 1
    assert server._process is None


def test_startup_failure_reports_early_process_exit() -> None:
    process = FakeProcess(returncode=2)

    server = LlamaCppServer(executable="llama-server")
    server._is_ready = AsyncMock(return_value=False)

    async def scenario():
        with (
            patch(
                "biomedical_rag.retrieval.llama_cpp_server.asyncio.create_subprocess_exec",
                new_callable=AsyncMock,
                return_value=process,
            ),
            pytest.raises(
                RuntimeError,
                match="exited during startup with exit code 2",
            ),
        ):
            await server.start()

    run_async(scenario())

    assert process.terminated is False
    assert server._process is None


@pytest.mark.parametrize(
    ("startup_timeout", "poll_interval"),
    [
        (0, 0.5),
        (-1, 0.5),
        (30, 0),
        (30, -1),
    ],
)
def test_constructor_rejects_invalid_timing_configuration(
    startup_timeout: float,
    poll_interval: float,
) -> None:
    with pytest.raises(ValueError):
        LlamaCppServer(
            startup_timeout=startup_timeout,
            poll_interval=poll_interval,
        )
