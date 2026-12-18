# Workflow Design — Researcher → Writer → Reviewer

## 1. Purpose

This project models a small editorial/research process as an explicit
[LangGraph](https://langchain-ai.github.io/langgraph/) workflow. A topic goes
in; three agent nodes run in a fixed order; a reviewed answer and the complete
shared state come out. The graph — not a hand-written sequence of function
calls in the CLI — is the execution mechanism (`graph.py`).

## 2. Workflow diagram

```mermaid
flowchart TD
    START([START]) --> RESEARCHER[RESEARCHER<br/>reads topic<br/>writes evidence, status]
    RESEARCHER --> WRITER[WRITER<br/>reads topic + evidence<br/>writes draft, status]
    WRITER --> REVIEWER[REVIEWER<br/>reads topic + evidence + draft<br/>writes feedback, score, revision_count, status]
    REVIEWER --> END([END])
```

The same diagram is provided as source for rendering in
[`diagrams/workflow.mmd`](../diagrams/workflow.mmd) and as ready-made images
in [`diagrams/workflow.svg`](../diagrams/workflow.svg) and
[`diagrams/workflow.png`](../diagrams/workflow.png) (for slides/submission).

## 3. Graph construction (`graph.py`)

```python
builder = StateGraph(WorkflowState)
builder.add_node("researcher", make_researcher_node(...))
builder.add_node("writer",     make_writer_node(...))
builder.add_node("reviewer",   make_reviewer_node(...))

builder.add_edge(START, "researcher")
builder.add_edge("researcher", "writer")
builder.add_edge("writer", "reviewer")
builder.add_edge("reviewer", END)

workflow = builder.compile()
```

Transitions are **fixed**. There are intentionally no conditional edges, no
loops back from Reviewer to Writer, and no extra nodes — the reviewer reports
feedback and a score; revising in a loop is out of scope for this assignment.

## 4. Shared state (`state.py`)

One typed state (`TypedDict`) is threaded through every node. LangGraph
merges each node's returned dictionary into the state, so each node returns
*only* the fields it owns:

| Field | Type | Written by | Meaning |
|---|---|---|---|
| `topic` | `str` | user / `create_initial_state()` | Research topic |
| `evidence` | `str` | Researcher | Research findings the writer may use |
| `draft` | `str` | Writer | Structured answer draft (the final answer) |
| `feedback` | `str` | Reviewer | Constructive review of the draft |
| `score` | `float` | Reviewer | Review score, 0–10 |
| `revision_count` | `int` | Reviewer (increments) | Number of reviews performed |
| `status` | `str` | every node | `initialized` → `research_completed` → `writing_completed` → `review_completed` |

### Node contracts

| Node | Reads | Returns (updates only) |
|---|---|---|
| Researcher | `topic` | `evidence`, `status="research_completed"` |
| Writer | `topic`, `evidence` | `draft`, `status="writing_completed"` |
| Reviewer | `topic`, `evidence`, `draft` | `feedback`, `score`, `revision_count`, `status="review_completed"` |

The Reviewer deliberately never returns `draft`: it evaluates the writer's
work, it does not silently replace it. Guards: Writer and Reviewer raise
`ValueError` if their required inputs are empty, so a broken ordering fails
loudly instead of producing empty output.

## 5. Model integration (Ollama)

- `config.py` reads `OLLAMA_MODEL` (default `llama3.2`) and
  `OLLAMA_BASE_URL` (default `http://localhost:11434`) from the environment /
  `.env`, and creates LangChain `ChatOllama` clients
  (`langchain-ollama`). `graph.py` creates a separate client per node so each
  agent invokes the model independently.
- `agents/base.py::invoke_llm` wraps every invocation: transport/connection
  failures become a clear `RuntimeError` ("Is Ollama running? Pull the
  model…") with the original error chained, and empty responses are treated
  as errors. No response is ever fabricated.
- **Mock mode (tests / offline demo):** `agents/mock_llm.py` provides a
  deterministic stand-in with the same `invoke()` interface. It is used by
  the pytest suite and by `python app.py --mock …`, which prints an explicit
  `[MOCK]` warning that no real model was invoked.

## 6. Execution sequence and logging

`app.py` configures Python's standard `logging` module. Nodes log their
start/completion (and failures) so the console shows the real execution
order:

```
[START] Workflow initialized
[RESEARCHER] Researching topic: ...
[RESEARCHER] Research completed
[WRITER] Generating answer...
[WRITER] Draft completed
[REVIEWER] Reviewing draft...
[REVIEWER] Review completed (score=...)
[END] Workflow completed successfully
```

(Each line is prefixed with a timestamp/level by the logging formatter.)
Prompts are never logged in full — only their length at DEBUG level — and no
secrets are logged.

## 7. Failure behaviour

| Failure | Behaviour |
|---|---|
| Ollama not running / wrong URL | `RuntimeError` with `ollama serve` / URL-check instructions; CLI exits non-zero and prints troubleshooting steps |
| Model not pulled | Same clear error (original Ollama error included) |
| `langchain-ollama` not installed | `RuntimeError` telling the user to `pip install -r requirements.txt` |
| Empty model response | `RuntimeError` (empty output is never silently accepted) |
| Missing state input (e.g. no evidence for Writer) | `ValueError` naming the missing field |

## 8. Testing strategy

`tests/test_workflow.py` (pytest, mocked LLM — no Ollama server needed):

- state shape/types and initial-state defaults;
- each node returns exactly its own update fields;
- reviewer score parsing/clamping and that it preserves `draft`;
- graph compiles, contains the three nodes and the four fixed edges
  (`START → researcher → writer → reviewer → END`);
- end-to-end run reaches `status == "review_completed"` with evidence,
  draft, feedback, a float score in [0, 10], and `revision_count == 1`;
- node invocation order is researcher → writer → reviewer;
- unavailable-Ollama failures surface as a meaningful error.
