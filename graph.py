"""LangGraph workflow construction: START -> RESEARCHER -> WRITER -> REVIEWER -> END.

The graph (not a sequential function-call pipeline in ``app.py``) is the
actual execution mechanism. Transitions are fixed: there are no conditional
edges, loops, or extra nodes, per the assignment specification.
"""

from __future__ import annotations

import logging
from typing import Any

from langgraph.graph import END, START, StateGraph

from agents.researcher import make_researcher_node
from agents.reviewer import make_reviewer_node
from agents.writer import make_writer_node
from state import WorkflowState

logger = logging.getLogger(__name__)


def build_workflow(llm: Any = None, settings: Any = None):
    """Build and compile the fixed Researcher -> Writer -> Reviewer workflow.

    Args:
        llm: An optional (mock) language-model object shared by all nodes.
            Used by tests and by ``app.py --mock``. When ``None`` (the normal
            path), a separate real ``ChatOllama`` client is created for each
            node from ``settings``/environment configuration, so each node
            invokes the model independently.
        settings: Optional ``config.Settings`` used when ``llm`` is ``None``.

    Returns:
        The compiled LangGraph workflow, callable via ``.invoke(state)``.
    """
    if llm is not None:
        researcher_llm = writer_llm = reviewer_llm = llm
    else:
        from config import create_llm, load_settings

        settings = settings or load_settings()
        researcher_llm = create_llm(settings)
        writer_llm = create_llm(settings)
        reviewer_llm = create_llm(settings)
        logger.debug(
            "Created Ollama clients (model=%s, base_url=%s)",
            settings.ollama_model,
            settings.ollama_base_url,
        )

    builder = StateGraph(WorkflowState)
    builder.add_node("researcher", make_researcher_node(researcher_llm))
    builder.add_node("writer", make_writer_node(writer_llm))
    builder.add_node("reviewer", make_reviewer_node(reviewer_llm))

    # Fixed transitions required by the assignment.
    builder.add_edge(START, "researcher")
    builder.add_edge("researcher", "writer")
    builder.add_edge("writer", "reviewer")
    builder.add_edge("reviewer", END)

    compiled = builder.compile()
    logger.debug("Workflow graph compiled: START -> researcher -> writer -> reviewer -> END")
    return compiled


# Friendly alias.
get_workflow = build_workflow
create_workflow = build_workflow
