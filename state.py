"""Typed shared workflow state for the LangGraph Researcher-Writer-Reviewer workflow.

Every node reads from and partially updates this single ``WorkflowState``.
LangGraph merges the dictionary returned by each node into the shared state,
so a node only returns the fields it owns (see ``graph.py`` and ``agents/``).
"""

from typing import TypedDict


class WorkflowState(TypedDict):
    """Shared state passed between all agent nodes in the graph."""

    topic: str
    evidence: str
    draft: str
    feedback: str
    score: float
    revision_count: int
    status: str


def create_initial_state(topic: str) -> WorkflowState:
    """Create the initial state used to start a workflow run.

    Args:
        topic: The research topic entered by the user. Must be non-empty.

    Returns:
        A ``WorkflowState`` with the topic set and all other fields at
        their initial (empty / zero) values.

    Raises:
        ValueError: If ``topic`` is empty or only whitespace.
    """
    cleaned = (topic or "").strip()
    if not cleaned:
        raise ValueError("A non-empty research topic is required to start the workflow.")
    return WorkflowState(
        topic=cleaned,
        evidence="",
        draft="",
        feedback="",
        score=0.0,
        revision_count=0,
        status="initialized",
    )
