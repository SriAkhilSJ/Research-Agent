"""Reviewer node: evaluates the draft, giving feedback and a numeric score.

The reviewer never replaces the writer's draft — it only returns
``feedback``, ``score``, ``revision_count``, and ``status`` updates.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Callable

from agents.base import invoke_llm
from state import WorkflowState

logger = logging.getLogger(__name__)

REVIEWER_PROMPT_TEMPLATE = """You are the REVIEWER agent in a research workflow.
Your job is to evaluate the draft below for relevance to the topic, clarity,
completeness, and consistency with the evidence. Do NOT rewrite the draft.

Topic: {topic}

Evidence:
{evidence}

Draft:
{draft}

Task:
- Give constructive feedback: note strengths first, then specific improvements.
- Reply in exactly this format (the score line is parsed automatically):

SCORE: <a number from 0 to 10, where 10 is excellent>
FEEDBACK: <your constructive review feedback>
"""


def build_reviewer_prompt(topic: str, evidence: str, draft: str) -> str:
    return REVIEWER_PROMPT_TEMPLATE.format(topic=topic, evidence=evidence, draft=draft)


_SCORE_PATTERN = re.compile(r"SCORE\s*:\s*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)
_FEEDBACK_PATTERN = re.compile(r"FEEDBACK\s*:\s*(.*)", re.IGNORECASE | re.DOTALL)


def parse_review(review_text: str) -> tuple[str, float]:
    """Parse ``(feedback, score)`` from the reviewer's response text.

    Expects a ``SCORE: <0-10>`` line and a ``FEEDBACK: ...`` section. If no
    score is found the score defaults to ``0.0`` and the whole text is used
    as feedback (with a warning logged) — the text is never discarded.
    Scores are clamped to the 0-10 range.
    """
    text = (review_text or "").strip()
    score_match = _SCORE_PATTERN.search(text)
    if score_match:
        score = float(score_match.group(1))
    else:
        logger.warning("[REVIEWER] No SCORE value found in review; defaulting score to 0.0")
        score = 0.0
    score = max(0.0, min(10.0, score))

    feedback_match = _FEEDBACK_PATTERN.search(text)
    feedback = feedback_match.group(1).strip() if feedback_match else text
    if not feedback:
        feedback = text or "No feedback provided."
    return feedback, score


def reviewer_node(state: WorkflowState, llm: Any = None) -> dict[str, Any]:
    """Review the draft in state; return feedback/score/revision/status updates only."""
    topic = (state.get("topic") or "").strip()
    evidence = (state.get("evidence") or "").strip()
    draft = (state.get("draft") or "").strip()
    if not topic:
        raise ValueError("Reviewer node requires a non-empty 'topic' in the workflow state.")
    if not evidence:
        raise ValueError("Reviewer node requires non-empty 'evidence' in the workflow state.")
    if not draft:
        raise ValueError(
            "Reviewer node requires a non-empty 'draft' in the workflow state; "
            "the Writer node must run before the Reviewer node."
        )

    if llm is None:  # pragma: no cover - real runs inject/bind the LLM via graph.py
        from config import create_llm, load_settings

        llm = create_llm(load_settings())

    logger.info("[REVIEWER] Reviewing draft...")
    try:
        review_text = invoke_llm(
            llm, build_reviewer_prompt(topic, evidence, draft), node_name="REVIEWER"
        )
    except Exception:
        logger.error("[REVIEWER] Review failed")
        raise

    feedback, score = parse_review(review_text)
    revision_count = int(state.get("revision_count", 0) or 0) + 1
    logger.info("[REVIEWER] Review completed (score=%s)", score)

    # Deliberately does NOT include 'draft': the reviewer reviews, it does not rewrite.
    return {
        "feedback": feedback,
        "score": score,
        "revision_count": revision_count,
        "status": "review_completed",
    }


def make_reviewer_node(llm: Any) -> Callable[[WorkflowState], dict[str, Any]]:
    """Bind an LLM instance to the reviewer node (used by graph construction)."""

    def node(state: WorkflowState) -> dict[str, Any]:
        return reviewer_node(state, llm=llm)

    node.__name__ = "reviewer"
    return node
