"""Configuration for Ollama integration.

Settings are read from environment variables (optionally via a local
``.env`` file, see ``.env.example``) so the model name and server URL can
be changed without editing source code.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, replace

try:  # Optional convenience: load a local .env file if python-dotenv is installed.
    from dotenv import load_dotenv

    load_dotenv()
except Exception:  # pragma: no cover - dotenv is optional at runtime
    pass


DEFAULT_OLLAMA_MODEL = "llama3.2"
DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"


@dataclass(frozen=True)
class Settings:
    """Runtime configuration for the workflow."""

    ollama_model: str = DEFAULT_OLLAMA_MODEL
    ollama_base_url: str = DEFAULT_OLLAMA_BASE_URL
    request_timeout: int = 120


def load_settings() -> Settings:
    """Load settings from environment variables, falling back to defaults.

    Environment variables:
        OLLAMA_MODEL:     Model name (default ``llama3.2``). Pull it first
                          with ``ollama pull llama3.2``.
        OLLAMA_BASE_URL:  Ollama server URL (default
                          ``http://localhost:11434``). ``OLLAMA_HOST`` is
                          also accepted for compatibility.
        OLLAMA_TIMEOUT:   Request timeout in seconds (default ``120``).
    """
    model = (os.getenv("OLLAMA_MODEL") or DEFAULT_OLLAMA_MODEL).strip()
    base_url = (
        os.getenv("OLLAMA_BASE_URL") or os.getenv("OLLAMA_HOST") or DEFAULT_OLLAMA_BASE_URL
    ).strip().rstrip("/")

    timeout_raw = os.getenv("OLLAMA_TIMEOUT", "").strip()
    try:
        timeout = int(timeout_raw) if timeout_raw else 120
    except ValueError:
        timeout = 120

    return Settings(ollama_model=model, ollama_base_url=base_url, request_timeout=timeout)


def with_overrides(settings: Settings, model: str | None = None, base_url: str | None = None) -> Settings:
    """Return a copy of ``settings`` with optional CLI overrides applied."""
    updates = {}
    if model:
        updates["ollama_model"] = model.strip()
    if base_url:
        updates["ollama_base_url"] = base_url.strip().rstrip("/")
    return replace(settings, **updates)


def create_llm(settings: Settings | None = None):
    """Create a LangChain ``ChatOllama`` client for the configured model.

    Raises:
        RuntimeError: If ``langchain-ollama`` is not installed, with
            instructions on how to fix it.
    """
    settings = settings or load_settings()
    try:
        from langchain_ollama import ChatOllama
    except ImportError as exc:  # pragma: no cover - exercised only without the dependency
        raise RuntimeError(
            "The 'langchain-ollama' package is not installed, so the Ollama "
            "model cannot be created. Install the project dependencies with:\n"
            "    pip install -r requirements.txt\n"
            f"Original import error: {exc}"
        ) from exc

    return ChatOllama(
        model=settings.ollama_model,
        base_url=settings.ollama_base_url,
        temperature=0.2,
    )
