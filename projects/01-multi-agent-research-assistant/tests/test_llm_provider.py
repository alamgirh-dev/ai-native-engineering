
import langchain_ollama
import pytest


def test_ollama_provider_uses_default_configuration(monkeypatch):
    captured = {}

    class FakeChatOllama:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(langchain_ollama, "ChatOllama", FakeChatOllama)

    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    monkeypatch.delenv("LLM_TEMPERATURE", raising=False)

    from research_assistant.llm.provider import create_chat_model

    create_chat_model()

    assert captured["model"] == "qwen3:1.7b"
    assert captured["base_url"] == "http://localhost:11434"
    assert captured["temperature"] == 0.2


def test_ollama_provider_uses_environment_configuration(monkeypatch):
    captured = {}

    class FakeChatOllama:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(langchain_ollama, "ChatOllama", FakeChatOllama)

    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("LLM_MODEL", "qwen3:1.7b")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://localhost:11434")
    monkeypatch.setenv("LLM_TEMPERATURE", "0.5")

    from research_assistant.llm.provider import create_chat_model

    create_chat_model()

    assert captured["model"] == "qwen3:1.7b"
    assert captured["base_url"] == "http://localhost:11434"
    assert captured["temperature"] == 0.5


def test_unsupported_provider_raises_error():
    from research_assistant.llm.provider import create_chat_model

    with pytest.raises(ValueError, match="Unsupported LLM provider"):
        create_chat_model(provider="unsupported")


def test_openai_provider_requires_api_key(monkeypatch):
    from research_assistant.llm.provider import create_chat_model

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    with pytest.raises(ValueError, match="OPENAI_API_KEY is required"):
        create_chat_model(provider="openai", model="test-model")


def test_anthropic_provider_requires_api_key(monkeypatch):
    from research_assistant.llm.provider import create_chat_model

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    with pytest.raises(ValueError, match="ANTHROPIC_API_KEY is required"):
        create_chat_model(provider="anthropic", model="test-model")
