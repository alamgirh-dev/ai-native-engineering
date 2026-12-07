"""Manage the lifecycle of the local llama.cpp reranking server."""

from __future__ import annotations

import asyncio
import os
import shutil
import subprocess
from types import TracebackType
from typing import Self

import httpx
from dotenv import load_dotenv

from biomedical_rag.retrieval.reranking import LLAMA_CPP_RERANK_URL

load_dotenv()

LLAMA_CPP_SERVER_URL = LLAMA_CPP_RERANK_URL.removesuffix("/v1/rerank")
LLAMA_CPP_HEALTH_URL = f"{LLAMA_CPP_SERVER_URL}/health"

LLAMA_CPP_MODEL_REPOSITORY = "Voodisss/Qwen3-Reranker-0.6B-GGUF-llama_cpp:Q4_K_M"

LLAMA_CPP_HOST = "127.0.0.1"
LLAMA_CPP_PORT = 9931
LLAMA_CPP_CONTEXT_SIZE = 8192
LLAMA_CPP_GPU_DEVICE = "Vulkan0"
LLAMA_CPP_GPU_LAYERS = 99


class LlamaCppServer:
    """Start, monitor, and stop the local llama.cpp reranking server."""

    def __init__(
        self,
        executable: str | None = None,
        startup_timeout: float = 300.0,
        poll_interval: float = 0.5,
    ) -> None:
        if startup_timeout <= 0:
            raise ValueError("startup_timeout must be greater than zero.")

        if poll_interval <= 0:
            raise ValueError("poll_interval must be greater than zero.")

        configured_executable = executable or os.environ.get("LLAMA_SERVER_EXECUTABLE")

        self.executable = (
            configured_executable
            or shutil.which("llama-server")
            or shutil.which("llama-server.exe")
        )

        self.startup_timeout = startup_timeout
        self.poll_interval = poll_interval
        self._process: asyncio.subprocess.Process | None = None

    @staticmethod
    async def _is_ready(client: httpx.AsyncClient) -> bool:
        """Return whether the local llama.cpp server is ready."""

        try:
            response = await client.get(LLAMA_CPP_HEALTH_URL)
        except httpx.HTTPError:
            return False

        if response.status_code != 200:
            return False

        try:
            payload = response.json()
        except ValueError:
            return False

        return isinstance(payload, dict) and payload.get("status") == "ok"

    async def start(self) -> None:
        """Reuse a ready server or start a new application-managed process."""

        if self._process is not None and self._process.returncode is None:
            return

        self._process = None

        async with httpx.AsyncClient(timeout=httpx.Timeout(2.0)) as client:
            if await self._is_ready(client):
                print("Using the already running llama.cpp reranking server.")
                return

            if not self.executable:
                raise FileNotFoundError(
                    "llama-server.exe was not found. Ensure llama.cpp is "
                    "installed and available on PATH, or set the "
                    "LLAMA_SERVER_EXECUTABLE environment variable."
                )

            command = [
                self.executable,
                "--hf-repo",
                LLAMA_CPP_MODEL_REPOSITORY,
                "--reranking",
                "--pooling",
                "rank",
                "--embedding",
                "--ctx-size",
                str(LLAMA_CPP_CONTEXT_SIZE),
                "--device",
                LLAMA_CPP_GPU_DEVICE,
                "--n-gpu-layers",
                str(LLAMA_CPP_GPU_LAYERS),
                "--host",
                LLAMA_CPP_HOST,
                "--port",
                str(LLAMA_CPP_PORT),
            ]

            print("Starting the local Qwen3 reranking server...")

            self._process = await asyncio.create_subprocess_exec(
                *command,
                stdin=subprocess.DEVNULL,
            )

            try:
                await self._wait_until_ready(client)
            except BaseException:
                await self.stop()
                raise

            print("The local Qwen3 reranking server is ready.")

    async def _wait_until_ready(self, client: httpx.AsyncClient) -> None:
        """Wait until the model is loaded and the health endpoint is ready."""

        if self._process is None:
            raise RuntimeError("llama-server process was not started.")

        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.startup_timeout

        while loop.time() < deadline:
            if self._process.returncode is not None:
                raise RuntimeError(
                    f"llama-server exited during startup with exit code {self._process.returncode}."
                )

            if await self._is_ready(client):
                return

            await asyncio.sleep(self.poll_interval)

        raise TimeoutError(
            f"llama-server did not become ready within {self.startup_timeout:.1f} seconds."
        )

    async def stop(self) -> None:
        """Stop only the server process started by this instance."""

        process = self._process
        self._process = None

        if process is None:
            return

        if process.returncode is not None:
            await process.wait()
            return

        print("Stopping the application-managed llama.cpp server...")

        try:
            process.terminate()
        except ProcessLookupError:
            pass

        try:
            await asyncio.wait_for(process.wait(), timeout=10.0)
        except TimeoutError:
            try:
                process.kill()
            except ProcessLookupError:
                pass

            await process.wait()

    async def __aenter__(self) -> Self:
        """Start the server when entering the asynchronous context."""

        await self.start()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Stop the managed server when leaving the asynchronous context."""

        await self.stop()
