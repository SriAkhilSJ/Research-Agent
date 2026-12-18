"""Automated tests for the LangGraph Researcher -> Writer -> Reviewer workflow.

All tests use mocked LLM responses (see ``agents.mock_llm``), so they run
without a real Ollama server. Run with:  python -m pytest tests/ -v
"""

from __future__ import annotations

import pytest

from agents.mock_llm import DeterministicMockLLM
from agents.researcher import researcher_node
from agents.reviewer import parse_review, reviewer_node
from agents.writer import writer_node
from config import load_settings
from graph import build_workflow
from state import WorkflowState, create_initial_state

REQUIRED_FIELDS = {
    "topic",
    "evidence",
    "draft",
    "feedback",
    "score",
    "revision_count",
    "status",
}
TOPIC = "Artificial intelligence in healthcare"


class StubLLM:
    """LLM stub returning one fixed response for every prompt."""

    def __init__(self, response: str):
        self.response = response
        self.prompts: list[str] = []

    def invoke(self, prompt):
        self.prompts.append(str(prompt))

        class _Message:
            content = self.response

        return _Message()


class FailingLLM:
    """LLM stub that simulates an unavailable Ollama service."""

    def invoke(self, prompt):  # noqa: ARG002 - intentionally unused
        raise ConnectionError("Connection refused: simulated Ollama unavailable")


# --------------------------------------------------------------------------
# Shared state
# --------------------------------------------------------------------------


def test_state_contains_all_required_fields():
    assert set(WorkflowState.__annotations__.keys()) == REQUIRED_FIELDS


def test_state_field_types():
    annotations = WorkflowState.__annotations__
    assert annotations["topic"] is str
    assert annotations["evidence"] is str
    assert annotations["draft"] is str
    assert annotations["feedback"] is str
    assert annotations["score"] is float
    assert annotations["revision_count"] is int
    assert annotations["status"] is str


def test_create_initial_state_defaults():
    state = create_initial_state(f"  {TOPIC}  ")
    assert state["topic"] == TOPIC  # stripped
    assert state["evidence"] == ""
    assert state["draft"] == ""
    assert state["feedback"] == ""
    assert state["score"] == 0.0
    assert state["revision_count"] == 0
    assert state["status"] == "initialized"
    assert set(state.keys()) == REQUIRED_FIELDS


def test_create_initial_state_rejects_empty_topic():
    with pytest.raises(ValueError):
        create_initial_state("   ")


# --------------------------------------------------------------------------
# Individual agent nodes: expected (partial) state updates only
# --------------------------------------------------------------------------


def test_researcher_node_updates_only_evidence_and_status():
    state = create_initial_state(TOPIC)
    updates = researcher_node(state, llm=DeterministicMockLLM())
    assert set(updates.keys()) == {"evidence", "status"}
    assert updates["evidence"]
    assert TOPIC in updates["evidence"]
    assert updates["status"] == "research_completed"


def test_writer_node_updates_only_draft_and_status():
    state = create_initial_state(TOPIC)
    state["evidence"] = "Some evidence about the topic."
    updates = writer_node(state, llm=DeterministicMockLLM())
    assert set(updates.keys()) == {"draft", "status"}
    assert updates["draft"]
    assert TOPIC in updates["draft"]
    assert updates["status"] == "writing_completed"


def test_writer_node_requires_evidence():
    state = create_initial_state(TOPIC)  # evidence still empty
    with pytest.raises(ValueError, match="evidence"):
        writer_node(state, llm=DeterministicMockLLM())


def test_reviewer_node_updates_only_review_fields_and_preserves_draft():
    state = create_initial_state(TOPIC)
    state["evidence"] = "Evidence text."
    state["draft"] = "A draft answer."
    updates = reviewer_node(state, llm=DeterministicMockLLM())
    assert set(updates.keys()) == {"feedback", "score", "revision_count", "status"}
    assert "draft" not in updates  # reviewer reviews; it does not rewrite
    assert updates["feedback"]
    assert isinstance(updates["score"], float)
    assert 0.0 <= updates["score"] <= 10.0
    assert updates["revision_count"] == 1
    assert updates["status"] == "review_completed"


def test_reviewer_node_requires_draft():
    state = create_initial_state(TOPIC)
    state["evidence"] = "Evidence text."
    with pytest.raises(ValueError, match="draft"):
        reviewer_node(state, llm=DeterministicMockLLM())


def test_parse_review_extracts_score_and_feedback():
    feedback, score = parse_review("SCORE: 7.25\nFEEDBACK: Clear but needs examples.")
    assert score == 7.25
    assert feedback == "Clear but needs examples."


def test_parse_review_clamps_out_of_range_score():
    _, score = parse_review("SCORE: 42\nFEEDBACK: Great.")
    assert score == 10.0


def test_parse_review_without_score_defaults_safely():
    feedback, score = parse_review("Just some plain feedback without a score line.")
    assert score == 0.0
    assert "plain feedback" in feedback


def test_nodes_raise_meaningful_error_when_ollama_unavailable():
    state = create_initial_state(TOPIC)
    with pytest.raises(RuntimeError, match="Ollama"):
        researcher_node(state, llm=FailingLLM())


# --------------------------------------------------------------------------
# Graph construction and end-to-end execution
# --------------------------------------------------------------------------


def test_graph_constructs_and_compiles_with_expected_nodes():
    workflow = build_workflow(llm=DeterministicMockLLM())
    assert workflow is not None
    graph = workflow.get_graph()
    # LangGraph versions differ: nodes may be a dict {id: node} or a list of node objects.
    if isinstance(graph.nodes, dict):
        node_names = set(graph.nodes.keys())
    else:
        node_names = {getattr(node, "id", str(node)) for node in graph.nodes}
    assert {"researcher", "writer", "reviewer"} <= node_names


def test_graph_edges_follow_fixed_start_to_end_sequence():
    workflow = build_workflow(llm=DeterministicMockLLM())
    edges = {(edge.source, edge.target) for edge in workflow.get_graph().edges}
    # LangGraph uses __start__/__end__ internally; normalise then assert order.
    normalised = {
        (src.replace("__start__", "START").replace("__end__", "END"),
         dst.replace("__start__", "START").replace("__end__", "END"))
        for src, dst in edges
    }
    assert ("START", "researcher") in normalised
    assert ("researcher", "writer") in normalised
    assert ("writer", "reviewer") in normalised
    assert ("reviewer", "END") in normalised


def test_full_workflow_reaches_final_state_with_all_outputs():
    mock = DeterministicMockLLM()
    workflow = build_workflow(llm=mock)
    final = workflow.invoke(create_initial_state(TOPIC))

    assert set(final.keys()) == REQUIRED_FIELDS
    assert final["topic"] == TOPIC
    assert final["evidence"]  # research evidence present
    assert final["draft"]  # writer draft / final answer present
    assert final["feedback"]  # reviewer feedback present
    assert isinstance(final["score"], float)
    assert 0.0 <= final["score"] <= 10.0
    assert final["revision_count"] == 1
    assert final["status"] == "review_completed"  # successful completion


def test_workflow_executes_nodes_in_researcher_writer_reviewer_order():
    mock = DeterministicMockLLM()
    workflow = build_workflow(llm=mock)
    workflow.invoke(create_initial_state(TOPIC))
    assert mock.kinds == ["researcher", "writer", "reviewer"]


def test_workflow_with_custom_stub_llm_produces_review_score():
    stub = StubLLM("SCORE: 6.5\nFEEDBACK: Adequate draft; add a concrete example.")
    # Researcher and writer get the same fixed text; reviewer parses its score.
    workflow = build_workflow(llm=stub)
    final = workflow.invoke(create_initial_state(TOPIC))
    assert final["score"] == 6.5
    assert "Adequate draft" in final["feedback"]
    assert final["status"] == "review_completed"
    assert len(stub.prompts) == 3  # one independent invocation per node


# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------


def test_default_settings_have_sensible_ollama_values(monkeypatch):
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)
    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    settings = load_settings()
    assert settings.ollama_model  # non-empty default model
    assert settings.ollama_base_url.startswith("http")
