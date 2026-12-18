"""Writer node: turns research evidence into a structured draft answer."""

from __future__ import annotations

import logging
from typing import Any, Callable

from agents.base import invoke_llm
from state import WorkflowState

logger = logging.getLogger(__name__)

WRITER_PROMPT_TEMPLATE = """You are the WRITER agent in a research workflow.
Your job is to write a structured, readable answer using ONLY the evidence below.

Topic: {topic}

Evidence:
{evidence}

Task:
- Use clear headings (for example: Introduction, Key points, Conclusion).
- Base every claim on the evidence above; do not introduce unsupported claims,
  invented citations, or invented statistics.
- Write for a reader who wants a concise, accurate overview of the topic.
- Return only the draft answer.
"""


def build_writer_prompt(topic: str, evidence: str) -> str:
    return WRITER_PROMPT_TEMPLATE.format(topic=topic, evidence=evidence)


def writer_node(state: WorkflowState, llm: Any = None) -> dict[str, Any]:
    """Write a draft from ``state['topic']`` + ``state['evidence']``.

    Returns only ``draft`` + ``status`` updates. Raises ``ValueError`` if the
    researcher evidence is missing, so ordering bugs are caught early.
    """
    topic = (state.get("topic") or "").strip()
    evidence = (state.get("evidence") or "").strip()
    if not topic:
        raise ValueError("Writer node requires a non-empty 'topic' in the workflow state.")
    if not evidence:
        raise ValueError(
            "Writer node requires non-empty 'evidence' in the workflow state; "
            "the Researcher node must run before the Writer node."
        )

    if llm is None:  # pragma: no cover - real runs inject/bind the LLM via graph.py
        from config import create_llm, load_settings

        llm = create_llm(load_settings())

    logger.info("[WRITER] Generating answer...")
    try:
        draft = invoke_llm(llm, build_writer_prompt(topic, evidence), node_name="WRITER")
    except Exception:
        logger.error("[WRITER] Draft generation failed")
        raise
    logger.info("[WRITER] Draft completed")

    return {"draft": draft, "status": "writing_completed"}


def make_writer_node(llm: Any) -> Callable[[WorkflowState], dict[str, Any]]:
    """Bind an LLM instance to the writer node (used by graph construction)."""

    def node(state: WorkflowState) -> dict[str, Any]:
        return writer_node(state, llm=llm)

    node.__name__ = "writer"
    return node
