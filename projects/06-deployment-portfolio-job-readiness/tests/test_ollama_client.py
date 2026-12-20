import json
from unittest.mock import MagicMock, patch
from urllib.error import HTTPError, URLError

import pytest

from backend.ollama_client import embed_text, generate


def mock_response(payload: object) -> MagicMock:
    response = MagicMock()
    response.__enter__.return_value = response
    response.read.return_value = json.dumps(payload).encode("utf-8")
    return response


def test_generate_returns_expected_response() -> None:
    response = mock_response({"done": True, "response": "Generated successfully."})

    with patch(
        "backend.ollama_client.urlopen",
        return_value=response,
    ) as mocked_urlopen:
        result = generate(
            "Test prompt",
            base_url="http://127.0.0.1:11434",
            model="granite3.3:2b",
            timeout_seconds=30,
        )

    request = mocked_urlopen.call_args.args[0]
    payload = json.loads(request.data.decode("utf-8"))

    assert result == "Generated successfully."
    assert request.full_url == "http://127.0.0.1:11434/api/generate"
    assert request.get_method() == "POST"
    assert payload["model"] == "granite3.3:2b"
    assert payload["prompt"] == "Test prompt"
    assert payload["stream"] is False
    assert mocked_urlopen.call_args.kwargs["timeout"] == 30


@pytest.mark.parametrize(
    ("prompt", "base_url", "model", "timeout_seconds"),
    [
        (" ", "http://127.0.0.1:11434", "granite3.3:2b", 30),
        ("Test", " ", "granite3.3:2b", 30),
        ("Test", "http://127.0.0.1:11434", " ", 30),
        ("Test", "http://127.0.0.1:11434", "granite3.3:2b", 0),
    ],
)
def test_generate_rejects_invalid_configuration(
    prompt: str,
    base_url: str,
    model: str,
    timeout_seconds: float,
) -> None:
    with pytest.raises(ValueError):
        generate(
            prompt,
            base_url=base_url,
            model=model,
            timeout_seconds=timeout_seconds,
        )


def test_generate_handles_http_error() -> None:
    error = HTTPError(
        "http://127.0.0.1:11434/api/generate",
        503,
        "Service Unavailable",
        None,
        None,
    )

    with (
        patch(
            "backend.ollama_client.urlopen",
            side_effect=error,
        ),
        pytest.raises(RuntimeError, match="HTTP 503"),
    ):
        generate(
            "Test",
            base_url="http://127.0.0.1:11434",
            model="granite3.3:2b",
            timeout_seconds=30,
        )


def test_generate_handles_connection_error() -> None:
    with (
        patch(
            "backend.ollama_client.urlopen",
            side_effect=URLError("Connection refused"),
        ),
        pytest.raises(RuntimeError, match="Could not communicate"),
    ):
        generate(
            "Test",
            base_url="http://127.0.0.1:11434",
            model="granite3.3:2b",
            timeout_seconds=30,
        )


def test_generate_handles_invalid_json() -> None:
    response = MagicMock()
    response.__enter__.return_value = response
    response.read.return_value = b"invalid-json"

    with (
        patch(
            "backend.ollama_client.urlopen",
            return_value=response,
        ),
        pytest.raises(RuntimeError, match="invalid JSON"),
    ):
        generate(
            "Test",
            base_url="http://127.0.0.1:11434",
            model="granite3.3:2b",
            timeout_seconds=30,
        )


def test_generate_rejects_invalid_response_structure() -> None:
    response = mock_response(["invalid", "structure"])

    with (
        patch(
            "backend.ollama_client.urlopen",
            return_value=response,
        ),
        pytest.raises(TypeError, match="invalid response structure"),
    ):
        generate(
            "Test",
            base_url="http://127.0.0.1:11434",
            model="granite3.3:2b",
            timeout_seconds=30,
        )


def test_generate_rejects_incomplete_generation() -> None:
    response = mock_response({"done": False, "response": "Incomplete"})

    with (
        patch(
            "backend.ollama_client.urlopen",
            return_value=response,
        ),
        pytest.raises(RuntimeError, match="did not complete"),
    ):
        generate(
            "Test",
            base_url="http://127.0.0.1:11434",
            model="granite3.3:2b",
            timeout_seconds=30,
        )


def test_generate_rejects_empty_response() -> None:
    response = mock_response({"done": True, "response": " "})

    with (
        patch(
            "backend.ollama_client.urlopen",
            return_value=response,
        ),
        pytest.raises(RuntimeError, match="empty generation"),
    ):
        generate(
            "Test",
            base_url="http://127.0.0.1:11434",
            model="granite3.3:2b",
            timeout_seconds=30,
        )


def test_embed_text_returns_float_vector_and_sends_expected_request() -> None:
    response = mock_response({"embedding": [0.1, 0.2, 3]})

    with patch(
        "backend.ollama_client.urlopen",
        return_value=response,
    ) as mocked_urlopen:
        vector = embed_text(
            "Biomedical research text",
            base_url="http://127.0.0.1:11434",
            model="nomic-embed-text:v1.5",
            timeout_seconds=45,
        )

    request = mocked_urlopen.call_args.args[0]
    payload = json.loads(request.data.decode("utf-8"))

    assert vector == [0.1, 0.2, 3.0]
    assert all(type(value) is float for value in vector)
    assert request.full_url == "http://127.0.0.1:11434/api/embeddings"
    assert request.get_method() == "POST"
    assert payload["model"] == "nomic-embed-text:v1.5"
    assert payload["prompt"] == "Biomedical research text"
    assert mocked_urlopen.call_args.kwargs["timeout"] == 45


@pytest.mark.parametrize(
    ("text", "base_url", "model", "timeout_seconds"),
    [
        (" ", "http://127.0.0.1:11434", "nomic-embed-text:v1.5", 30),
        ("Test", " ", "nomic-embed-text:v1.5", 30),
        ("Test", "http://127.0.0.1:11434", " ", 30),
        ("Test", "http://127.0.0.1:11434", "nomic-embed-text:v1.5", 0),
    ],
)
def test_embed_text_rejects_invalid_configuration(
    text: str,
    base_url: str,
    model: str,
    timeout_seconds: float,
) -> None:
    with (
        patch("backend.ollama_client.urlopen") as mocked_urlopen,
        pytest.raises(ValueError),
    ):
        embed_text(
            text,
            base_url=base_url,
            model=model,
            timeout_seconds=timeout_seconds,
        )

    mocked_urlopen.assert_not_called()


def test_embed_text_handles_http_error() -> None:
    error = HTTPError(
        "http://127.0.0.1:11434/api/embeddings",
        503,
        "Service Unavailable",
        None,
        None,
    )

    with (
        patch("backend.ollama_client.urlopen", side_effect=error),
        pytest.raises(RuntimeError, match="HTTP 503"),
    ):
        embed_text(
            "Test",
            base_url="http://127.0.0.1:11434",
            model="nomic-embed-text:v1.5",
            timeout_seconds=30,
        )


def test_embed_text_handles_connection_error() -> None:
    with (
        patch(
            "backend.ollama_client.urlopen",
            side_effect=URLError("Connection refused"),
        ),
        pytest.raises(RuntimeError, match="Could not communicate"),
    ):
        embed_text(
            "Test",
            base_url="http://127.0.0.1:11434",
            model="nomic-embed-text:v1.5",
            timeout_seconds=30,
        )


def test_embed_text_handles_invalid_json() -> None:
    response = MagicMock()
    response.__enter__.return_value = response
    response.read.return_value = b"invalid-json"

    with (
        patch("backend.ollama_client.urlopen", return_value=response),
        pytest.raises(RuntimeError, match="invalid embedding response"),
    ):
        embed_text(
            "Test",
            base_url="http://127.0.0.1:11434",
            model="nomic-embed-text:v1.5",
            timeout_seconds=30,
        )


def test_embed_text_rejects_invalid_response_structure() -> None:
    response = mock_response(["invalid", "structure"])

    with (
        patch("backend.ollama_client.urlopen", return_value=response),
        pytest.raises(TypeError, match="invalid response structure"),
    ):
        embed_text(
            "Test",
            base_url="http://127.0.0.1:11434",
            model="nomic-embed-text:v1.5",
            timeout_seconds=30,
        )


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"embedding": []},
    ],
)
def test_embed_text_rejects_missing_or_empty_embedding(
    payload: dict,
) -> None:
    response = mock_response(payload)

    with (
        patch("backend.ollama_client.urlopen", return_value=response),
        pytest.raises(RuntimeError, match="empty embedding"),
    ):
        embed_text(
            "Test",
            base_url="http://127.0.0.1:11434",
            model="nomic-embed-text:v1.5",
            timeout_seconds=30,
        )


@pytest.mark.parametrize("value", [True, "0.5"])
def test_embed_text_rejects_non_numeric_values(value: object) -> None:
    response = mock_response({"embedding": [value]})

    with (
        patch("backend.ollama_client.urlopen", return_value=response),
        pytest.raises(TypeError, match="non-numeric value"),
    ):
        embed_text(
            "Test",
            base_url="http://127.0.0.1:11434",
            model="nomic-embed-text:v1.5",
            timeout_seconds=30,
        )


@pytest.mark.parametrize(
    "value",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_embed_text_rejects_non_finite_values(value: float) -> None:
    response = mock_response({"embedding": [value]})

    with (
        patch("backend.ollama_client.urlopen", return_value=response),
        pytest.raises(RuntimeError, match="invalid numeric value"),
    ):
        embed_text(
            "Test",
            base_url="http://127.0.0.1:11434",
            model="nomic-embed-text:v1.5",
            timeout_seconds=30,
        )
