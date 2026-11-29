
"""LLM provider factory for local and cloud model providers."""

import os


def create_chat_model(provider: str | None = None, model: str | None = None):
    """Create a chat model using the selected provider."""

    selected_provider = (
        provider or os.getenv("LLM_PROVIDER", "ollama")
    ).strip().lower()

    selected_model = model or os.getenv("LLM_MODEL")

    temperature = float(os.getenv("LLM_TEMPERATURE", "0.2"))

    if selected_provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=selected_model or "qwen3:1.7b",
            base_url=os.getenv(
                "OLLAMA_BASE_URL",
                "http://localhost:11434",
            ),
            temperature=temperature,
        )

    if selected_provider == "openai":
        api_key = os.getenv("OPENAI_API_KEY")

        if not api_key:
            raise ValueError("OPENAI_API_KEY is required for the OpenAI provider.")

        if not selected_model:
            raise ValueError("LLM_MODEL is required for the OpenAI provider.")

        try:
            from langchain_openai import ChatOpenAI
        except ImportError as exc:
            raise ImportError(
                "Install langchain-openai to use the OpenAI provider."
            ) from exc

        return ChatOpenAI(
            model=selected_model,
            api_key=api_key,
            temperature=temperature,
        )

    if selected_provider == "anthropic":
        api_key = os.getenv("ANTHROPIC_API_KEY")

        if not api_key:
            raise ValueError(
                "ANTHROPIC_API_KEY is required for the Anthropic provider."
            )

        if not selected_model:
            raise ValueError("LLM_MODEL is required for the Anthropic provider.")

        try:
            from langchain_anthropic import ChatAnthropic
        except ImportError as exc:
            raise ImportError(
                "Install langchain-anthropic to use the Anthropic provider."
            ) from exc

        return ChatAnthropic(
            model=selected_model,
            api_key=api_key,
            temperature=temperature,
        )

    raise ValueError(
        f"Unsupported LLM provider: {selected_provider}. "
        "Supported providers: ollama, openai, anthropic."
    )
