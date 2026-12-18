"""Researcher node: gathers research findings (evidence) for the topic."""

from __future__ import annotations

import logging
from typing import Any, Callable

from agents.base import invoke_llm
from state import WorkflowState

logger = logging.getLogger(__name__)

RESEARCHER_PROMPT_TEMPLATE = """You are the RESEARCHER agent in a research workflow.
Your job is to gather clear, useful research findings for the topic below.

Topic: {topic}

Task:
- Summarise the key concepts, facts, benefits, challenges, and open questions
  relevant to the topic.
- Write concise bullet-point evidence that a writer can rely on.
- Do not invent citations, URLs, statistics, or quotes. If something is
  uncertain, say so.
- Return only the research evidence summary.
"""


def build_researcher_prompt(topic: str) -> str:
    return RESEARCHER_PROMPT_TEMPLATE.format(topic=topic)


def researcher_node(state: WorkflowState, llm: Any = None) -> dict[str, Any]:
    """Research ``state['topic']`` and return only ``evidence`` + ``status`` updates."""
    topic = (state.get("topic") or "").strip()
    if not topic:
        raise ValueError("Researcher node requires a non-empty 'topic' in the workflow state.")

    if llm is None:  # pragma: no cover - exercised via build_workflow/create_llm in real runs
        from config import create_llm, load_settings

        llm = create_llm(load_settings())

    logger.info("[RESEARCHER] Researching topic: %s", topic)
    try:
        evidence = invoke_llm(llm, build_researcher_prompt(topic), node_name="RESEARCHER")
    except Exception:
        logger.error("[RESEARCHER] Research failed for topic: %s", topic)
        raise
    logger.info("[RESEARCHER] Research completed")

    # Return ONLY the fields this node owns.
    return {"evidence": evidence, "status": "research_completed"}


def make_researcher_node(llm: Any) -> Callable[[WorkflowState], dict[str, Any]]:
    """Bind an LLM instance to the researcher node (used by graph construction)."""

    def node(state: WorkflowState) -> dict[str, Any]:
        return researcher_node(state, llm=llm)

    node.__name__ = "researcher"
    return node
