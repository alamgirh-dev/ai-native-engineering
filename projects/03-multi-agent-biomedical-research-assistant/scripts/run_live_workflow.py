"""Run or resume the live workflow and keep every Ollama response."""

import argparse
import json
import sys
import time
from collections.abc import Callable, Iterator
from datetime import datetime
from pathlib import Path
from types import TracebackType
from typing import Any, Self
from urllib.request import Request, urlopen

import multi_agent_biomedical_research_assistant.analysis as analysis_module
import multi_agent_biomedical_research_assistant.planning as planning_module
import multi_agent_biomedical_research_assistant.validation as validation_module
from multi_agent_biomedical_research_assistant.pipeline import (
    configured_model,
    run_research,
)

QUESTION = (
    "Among adults with cardiovascular conditions, what cardiovascular "
    "outcomes, population characteristics, subgroup findings, study "
    "designs, comparators, numerical results, and author-reported "
    "limitations are reported in PubMed studies? "
    "Synthesize only findings directly supported by retrieved abstracts."
)


def capture_urlopen(
    original_urlopen: Callable[..., Any],
    captured_response: dict[str, Any] | list[dict[str, Any]],
) -> Callable[..., Any]:
    """Capture HTTP responses without buffering streaming output."""

    class CapturingResponse:
        def __init__(self, response: Any, captured_response: dict[str, Any]) -> None:
            self._target = captured_response
            self._response = response
            self._body = bytearray()
            self._finished = False
            self._captured = False

        def __enter__(self) -> Self:
            self._response.__enter__()
            return self

        def __exit__(
            self,
            exc_type: type[BaseException] | None,
            exc_value: BaseException | None,
            traceback: TracebackType | None,
        ) -> Any:
            self._store_capture()
            return self._response.__exit__(
                exc_type,
                exc_value,
                traceback,
            )

        def __iter__(self) -> Iterator[bytes]:
            for chunk in self._response:
                self._body.extend(chunk)
                yield chunk

            self._finished = True
            self._store_capture()

        def read(self, size: int = -1) -> bytes:
            chunk = self._response.read(size)

            if chunk:
                self._body.extend(chunk)

            if not chunk or size < 0:
                self._finished = True
                self._store_capture()

            return chunk

        def readline(self, size: int = -1) -> bytes:
            chunk = self._response.readline(size)

            if chunk:
                self._body.extend(chunk)
            else:
                self._finished = True
                self._store_capture()

            return chunk

        def __getattr__(self, name: str) -> Any:
            return getattr(self._response, name)

        def _store_capture(self) -> None:
            if self._captured:
                return

            self._captured = True
            response_body = bytes(self._body)

            self._target["capture_complete"] = self._finished

            try:
                payload = json.loads(response_body)
            except (json.JSONDecodeError, UnicodeDecodeError):
                self._target["raw_http_body"] = response_body.decode(
                    "utf-8",
                    errors="replace",
                )
            else:
                if isinstance(payload, dict):
                    self._target.update(payload)
                else:
                    self._target["payload"] = payload

    def wrapped_urlopen(
        request: Request,
        timeout: float = 600.0,
    ) -> Any:
        response = original_urlopen(request, timeout=timeout)
        target = captured_response

        if isinstance(captured_response, list):
            target = {}
            captured_response.append(target)

        return CapturingResponse(response, target)

    return wrapped_urlopen


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--question", help="Research question (defaults to the sample question).")
    parser.add_argument("--resume", metavar="RUN_ID", help="Continue a failed run.")
    args = parser.parse_args()

    run_id = args.resume or datetime.now().strftime("%Y%m%d_%H%M%S")
    question = args.question if args.resume else args.question or QUESTION
    model = configured_model()
    captures: dict[str, list[dict[str, Any]]] = {
        "planning": [],
        "analysis": [],
        "validation": [],
    }
    modules = {
        "planning": planning_module,
        "analysis": analysis_module,
        "validation": validation_module,
    }

    for name, module in modules.items():
        module.urlopen = capture_urlopen(urlopen, captures[name])

    print("=== MULTI-AGENT BIOMEDICAL WORKFLOW ===")
    print(f"MODEL: {model}")
    print(f"RUN ID: {run_id}")

    started = time.perf_counter()

    try:
        outcome = run_research(run_id, question, model=model)
    finally:
        for module in modules.values():
            module.urlopen = urlopen

    elapsed = time.perf_counter() - started
    output_dir = Path(__file__).resolve().parents[1] / "artifacts" / "live_runs"
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / f"run_{run_id}_{datetime.now():%H%M%S}.json"
    output.write_text(
        json.dumps(
            {
                **outcome,
                "elapsed_seconds": round(elapsed, 2),
                "ollama_http_responses": captures,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    state = outcome["state"]

    if outcome["status"] == "completed":
        print("\n=== RETRIEVED PUBMED EVIDENCE ===")
        for article in state["retrieved_evidence"]:
            print(f"{article['pmid']}: {article['title']}")

        print("\n=== FINAL RESEARCH ANSWER ===")
        print(state["final_answer"])

    print("\n=== WORKFLOW TRACE ===")
    print(json.dumps(outcome["workflow_trace"], ensure_ascii=False, indent=2))
    print(f"\nTOTAL EXECUTION TIME: {elapsed:.2f}s")
    print(f"RUN RECORD: {output}")

    if outcome["status"] != "completed":
        print(f"\nLIVE WORKFLOW FAILED at {outcome['failed_agent']}: {outcome['error']}")
        print(f"To resume: python scripts\\run_live_workflow.py --resume {run_id}")
        raise SystemExit(1)

    print("LIVE WORKFLOW COMPLETED")


if __name__ == "__main__":
    main()
