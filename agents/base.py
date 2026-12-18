"""Shared helpers for invoking the language model from agent nodes."""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


def extract_content(response: Any) -> str:
    """Extract plain text from a LangChain/Ollama (or mock) response.

    Handles plain strings, objects with a ``.content`` attribute (such as
    LangChain ``AIMessage``), and list-style content blocks.
    """
    if response is None:
        return ""
    if isinstance(response, str):
        return response.strip()

    content = getattr(response, "content", response)
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict):
                parts.append(str(block.get("text", "")))
            else:
                parts.append(str(block))
        return "".join(parts).strip()
    return str(content).strip()


def invoke_llm(llm: Any, prompt: str, node_name: str = "agent") -> str:
    """Invoke ``llm`` with ``prompt`` and return the extracted text.

    Any invocation failure (most commonly: Ollama is not running, the model
    has not been pulled, or the base URL is wrong) is re-raised as a
    ``RuntimeError`` with actionable troubleshooting instructions. The
    original error is preserved via exception chaining. This function never
    fabricates a response.
    """
    logger.debug("[%s] Invoking model (prompt length=%d chars)", node_name, len(prompt))
    try:
        response = llm.invoke(prompt)
    except Exception as exc:
        logger.error("[%s] Model invocation failed: %s", node_name, exc)
        raise RuntimeError(
            f"The {node_name} node could not invoke the Ollama model. "
            "Check that Ollama is running and the configured model has been pulled:\n"
            "    ollama serve\n"
            "    ollama pull <model-name>   (see OLLAMA_MODEL / .env.example)\n"
            "    curl http://localhost:11434/api/tags   (verify the server responds)\n"
            f"Original error: {exc}"
        ) from exc

    content = extract_content(response)
    if not content:
        logger.error("[%s] Model returned an empty response", node_name)
        raise RuntimeError(
            f"The {node_name} node received an empty response from the Ollama model. "
            "Try again, or try a different model with --model / OLLAMA_MODEL."
        )
    return content
