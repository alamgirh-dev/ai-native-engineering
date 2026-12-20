"""Local Ollama generation client."""

import json
import math
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def generate(
    prompt: str,
    *,
    base_url: str,
    model: str,
    timeout_seconds: float,
) -> str:
    """Generate text using the local Ollama API."""

    if not prompt.strip():
        raise ValueError("Prompt must not be empty.")

    if not base_url.strip():
        raise ValueError("Ollama base URL must not be empty.")

    if not model.strip():
        raise ValueError("Model name must not be empty.")

    if timeout_seconds <= 0:
        raise ValueError("Timeout must be greater than zero.")

    url = f"{base_url.rstrip('/')}/api/generate"

    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
    }

    request = Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urlopen(request, timeout=timeout_seconds) as response:
            result = json.loads(response.read().decode("utf-8"))

    except HTTPError as exc:
        raise RuntimeError(f"Ollama API returned HTTP {exc.code}.") from exc

    except (URLError, TimeoutError, OSError) as exc:
        raise RuntimeError(f"Could not communicate with Ollama: {exc}") from exc

    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError("Ollama returned an invalid JSON response.") from exc

    if not isinstance(result, dict):
        raise TypeError("Ollama returned an invalid response structure.")

    if result.get("done") is not True:
        raise RuntimeError("Ollama generation did not complete.")

    generated_text = result.get("response")

    if not isinstance(generated_text, str) or not generated_text.strip():
        raise RuntimeError("Ollama returned an empty generation.")

    return generated_text


def embed_text(
    text: str,
    *,
    base_url: str,
    model: str,
    timeout_seconds: float,
) -> list[float]:
    """Generate an embedding using the local Ollama API."""

    if not text.strip():
        raise ValueError("Text must not be empty.")

    if not base_url.strip():
        raise ValueError("Ollama base URL must not be empty.")

    if not model.strip():
        raise ValueError("Embedding model must not be empty.")

    if timeout_seconds <= 0:
        raise ValueError("Timeout must be greater than zero.")

    url = f"{base_url.rstrip('/')}/api/embeddings"

    payload = {
        "model": model,
        "prompt": text,
    }

    request = Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urlopen(request, timeout=timeout_seconds) as response:
            result = json.loads(response.read().decode("utf-8"))

    except HTTPError as exc:
        raise RuntimeError(f"Ollama embedding API returned HTTP {exc.code}.") from exc

    except (URLError, TimeoutError, OSError) as exc:
        raise RuntimeError(f"Could not communicate with Ollama: {exc}") from exc

    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError("Ollama returned an invalid embedding response.") from exc

    if not isinstance(result, dict):
        raise TypeError("Ollama returned an invalid response structure.")

    embedding = result.get("embedding")

    if not isinstance(embedding, list) or not embedding:
        raise RuntimeError("Ollama returned an empty embedding.")

    vector: list[float] = []

    for value in embedding:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError("Embedding contains a non-numeric value.")

        if not math.isfinite(value):
            raise RuntimeError("Embedding contains an invalid numeric value.")

        vector.append(float(value))

    return vector
