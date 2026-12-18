# LangGraph State & Workflow Designer — Researcher → Writer → Reviewer

A Python application that models a **Researcher → Writer → Reviewer** process
as an explicit [LangGraph](https://langchain-ai.github.io/langgraph/) workflow
graph (`StateGraph`), with a typed shared state, separate agent nodes, fixed
transitions, and a locally hosted [Ollama](https://ollama.com/) model.

![Workflow diagram](diagrams/workflow.png)

---

## 1. Project introduction

Many “multi-agent” demos are just sequential function calls in disguise. This
project instead builds a real LangGraph graph: a single typed
`WorkflowState` is threaded through three agent nodes connected by fixed
edges, and LangGraph itself drives execution from `START` to `END`. Each node
does one job, returns only the state fields it owns, and logs what it did —
so any student can open `graph.py` and see exactly how the workflow runs.

## 2. Problem statement

Given only a research topic, produce (a) relevant research evidence, (b) a
structured written answer based on that evidence, and (c) an independent
review of the answer with constructive feedback and a numeric score — while
keeping every intermediate result visible in one explicit, inspectable
workflow state.

## 3. Objectives

- Represent the process as a compiled LangGraph `StateGraph` (not a plain
  sequential pipeline).
- Use a typed shared state (`TypedDict`) with partial updates per node.
- Give Researcher, Writer, and Reviewer separate, single-responsibility
  nodes with **fixed** transitions (no conditional edges or loops).
- Integrate a local Ollama model via LangChain (`ChatOllama`) with
  configurable model name / base URL and honest error handling.
- Provide a simple CLI, execution logging, a workflow diagram, and automated
  tests that run without a real Ollama server (mocked LLM).

## 4. Architecture & workflow diagram

```
                START
                  |
                  v
             RESEARCHER
                  |
                  v
               WRITER
                  |
                  v
              REVIEWER
                  |
                  v
                END
```

```mermaid
flowchart TD
    START([START]) --> RESEARCHER[RESEARCHER<br/>reads topic<br/>writes evidence, status]
    RESEARCHER --> WRITER[WRITER<br/>reads topic + evidence<br/>writes draft, status]
    WRITER --> REVIEWER[REVIEWER<br/>reads topic + evidence + draft<br/>writes feedback, score, revision_count, status]
    REVIEWER --> END([END])
```

See [`docs/workflow.md`](docs/workflow.md) for the full design (node
contracts, state table, failure behaviour), [`diagrams/workflow.mmd`](diagrams/workflow.mmd)
for the Mermaid source, and [`diagrams/workflow.svg`](diagrams/workflow.svg) /
[`diagrams/workflow.png`](diagrams/workflow.png) for presentation-ready images.

## 5. Agent responsibilities

| Agent | Reads from state | Invokes model to… | Returns (updates only) |
|---|---|---|---|
| **Researcher** (`agents/researcher.py`) | `topic` | Produce a concise, useful evidence summary (key concepts, benefits, challenges, open questions) without invented citations | `evidence`, `status="research_completed"` |
| **Writer** (`agents/writer.py`) | `topic`, `evidence` | Write a structured answer (Introduction / Key points / Conclusion) using only the evidence | `draft`, `status="writing_completed"` |
| **Reviewer** (`agents/reviewer.py`) | `topic`, `evidence`, `draft` | Evaluate relevance, clarity, completeness and consistency; reply with a `SCORE:` line and `FEEDBACK:` | `feedback`, `score` (0–10 float), `revision_count` (+1), `status="review_completed"` |

The Reviewer **reviews** the draft — it never rewrites it (`draft` is not in
its update dict). Writer/Reviewer raise `ValueError` if their input evidence/
draft is missing, so ordering mistakes fail loudly.

## 6. Shared state

Defined in [`state.py`](state.py) using `TypedDict`:

```python
class WorkflowState(TypedDict):
    topic: str
    evidence: str
    draft: str
    feedback: str
    score: float
    revision_count: int
    status: str
```

`create_initial_state(topic)` seeds `topic` with empty/zero defaults and
`status="initialized"`. LangGraph merges each node's returned dict into the
shared state, which is how information flows between agents. `status`
progresses: `initialized → research_completed → writing_completed → review_completed`.

## 7. Technologies used

- Python 3.11+ (developed/tested on 3.11)
- [LangGraph](https://pypi.org/project/langgraph/) — `StateGraph`, `START`/`END`, graph compilation/execution
- [LangChain Ollama](https://pypi.org/project/langchain-ollama/) — `ChatOllama` client for a local Ollama server
- [Ollama](https://ollama.com/) — local LLM runtime (default model `llama3.2`)
- `python-dotenv` — optional `.env` loading
- `pytest` — automated tests (mocked LLM, no server needed)
- Python standard library `logging` — execution logging

## 8. Installation

```bash
git clone https://github.com/SriAkhilSJ/Research-Agent.git
cd Research-Agent

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 9. Ollama installation & model setup

1. Install Ollama from <https://ollama.com/download> (Windows/macOS installer,
   or the Linux script on the same page).
2. Start the server (usually automatic; manually if needed):

   ```bash
   ollama serve
   ```

3. Pull the default model:

   ```bash
   ollama pull llama3.2
   ```

4. Verify the server is reachable:

   ```bash
   curl http://localhost:11434/api/tags
   ```

Any other Ollama model works too — just change the model name (below).

## 10. Environment configuration

Configuration is read from environment variables (or a `.env` file copied
from [`.env.example`](.env.example)); no source edits are needed:

```bash
cp .env.example .env   # then edit if necessary
```

| Variable | Default | Meaning |
|---|---|---|
| `OLLAMA_MODEL` | `llama3.2` | Model name (must have been pulled with `ollama pull …`) |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server URL (`OLLAMA_HOST` also accepted) |
| `OLLAMA_TIMEOUT` | `120` | Request timeout in seconds |

CLI flags `--model` / `--base-url` override the environment for a single run.

## 11. Running the application

```bash
# Interactive: you will be prompted for a topic
python app.py

# Topic as an argument (real Ollama model)
python app.py "Artificial intelligence in healthcare"

# Explicit flags
python app.py --topic "Climate change" --model llama3.2 --base-url http://localhost:11434

# Offline demo WITHOUT Ollama (deterministic mock LLM, clearly labelled;
# no real model is invoked and output must not be presented as AI-generated)
python app.py --mock "Artificial intelligence in healthcare"
```

You will see each agent execute in order (see Sample execution), followed by
the research evidence, draft, feedback + score, the complete final shared
state (JSON), and the complete final answer.

## 12. Running the tests

```bash
python -m pytest tests/ -v
```

The suite uses a deterministic mock LLM (`agents/mock_llm.py`, same
`invoke()` interface as `ChatOllama`), so tests need **no Ollama server**.
It verifies: required state fields/types; each node returns exactly its own
update fields; the graph compiles with the three nodes and the four fixed
edges; node execution order is Researcher → Writer → Reviewer; the run ends
at `status="review_completed"` with evidence, draft, feedback, a float score
in [0, 10] and `revision_count == 1`; reviewer score parsing/clamping; and
that an unavailable Ollama surfaces as a clear `RuntimeError`.

## 13. Sample execution

Real run (one invocation per node, live execution log):

```
[START] Workflow initialized
[RESEARCHER] Researching topic: Artificial intelligence in healthcare
[RESEARCHER] Research completed
[WRITER] Generating answer...
[WRITER] Draft completed
[REVIEWER] Reviewing draft...
[REVIEWER] Review completed (score=8.5)
[END] Workflow completed successfully
```

> The sample below is from the explicitly-labelled `--mock` offline demo
> (deterministic mock LLM — **no real model was invoked**), captured from an
> actual run of `python app.py --mock "Artificial intelligence in healthcare"`.
> With a real Ollama model the wording and score will differ, but the
> structure is identical.

```
[MOCK] --mock mode: using a deterministic mock LLM. No real Ollama model was invoked; do not present this output as AI-generated.

======================================================================
TOPIC
======================================================================
Artificial intelligence in healthcare

======================================================================
RESEARCH EVIDENCE
======================================================================
Evidence about Artificial intelligence in healthcare:
- Key concept: Artificial intelligence in healthcare refers to an important area with several identifiable components and practical applications.
- Benefit: it can improve decision-making and outcomes when applied with reliable data and clear goals.
- Challenge: results depend on data quality, context, and responsible use; claims should be checked against sources.
- Open question: the strength of evidence varies by setting, so conclusions should state their scope.

======================================================================
GENERATED DRAFT (WRITER)
======================================================================
# Artificial intelligence in healthcare

## Introduction
This answer summarises what the available evidence says about Artificial intelligence in healthcare.

## Key points
- The evidence identifies the main concepts, benefits, and challenges associated with Artificial intelligence in healthcare.
- The points below follow directly from the research notes rather than from unsupported claims.

## Conclusion
In short, the evidence gives a clear, balanced picture of Artificial intelligence in healthcare; the reviewer feedback should be used to refine emphasis and examples.

======================================================================
REVIEW FEEDBACK (REVIEWER)
======================================================================
The draft is relevant to the topic, clearly structured, and consistent with the research evidence. It could be strengthened with one concrete example and a brief note on limitations.

======================================================================
REVIEW SUMMARY
======================================================================
Review Score:   8.5 / 10
Revision Count: 1
Final Status:   review_completed

======================================================================
FINAL SHARED WORKFLOW STATE
======================================================================
{
  "topic": "Artificial intelligence in healthcare",
  "evidence": "Evidence about Artificial intelligence in healthcare:\n- Key concept: ...",
  "draft": "# Artificial intelligence in healthcare\n\n## Introduction\n...",
  "feedback": "The draft is relevant to the topic, clearly structured, ...",
  "score": 8.5,
  "revision_count": 1,
  "status": "review_completed"
}
```

(In the log lines above, each line is prefixed with a timestamp and level by
Python's `logging` formatter, e.g. `07:33:30 | INFO     | [RESEARCHER] ...`.)

## 14. Expected output

After the graph reaches `END` the CLI prints, in order:

1. **Topic** — the entered research topic.
2. **Research Evidence** — Researcher's summary.
3. **Generated Draft** — Writer's structured answer.
4. **Review Feedback** — Reviewer's constructive feedback.
5. **Review Score** (0–10), **Revision Count**, **Final Status**
   (`review_completed`).
6. **Complete Final Shared Workflow State** (JSON) — all seven fields.
7. **Complete Final Answer** — the Writer's draft produced during graph execution.

## 15. Project structure

```
langgraph-workflow-designer/
├── app.py                  # CLI entry point: input, logging setup, final report
├── graph.py                # StateGraph construction (START → researcher → writer → reviewer → END)
├── state.py                # TypedDict WorkflowState + create_initial_state()
├── config.py               # Settings from env/.env; ChatOllama factory
├── agents/
│   ├── __init__.py
│   ├── base.py             # invoke_llm()/extract_content() shared helpers + error wrapping
│   ├── researcher.py       # Researcher node (topic → evidence)
│   ├── writer.py           # Writer node (topic + evidence → draft)
│   ├── reviewer.py         # Reviewer node (… → feedback, score, revision_count); score parsing
│   └── mock_llm.py         # Deterministic offline mock LLM (tests / --mock demo)
├── tests/
│   ├── __init__.py
│   └── test_workflow.py    # pytest suite (mocked LLM)
├── docs/
│   └── workflow.md         # Detailed workflow design document
├── diagrams/
│   ├── workflow.mmd        # Mermaid source
│   ├── workflow.svg        # Diagram (vector)
│   └── workflow.png        # Diagram (raster, for slides)
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## 16. Troubleshooting

| Symptom | Fix |
|---|---|
| `The RESEARCHER node could not invoke the Ollama model… Connection refused` | Ollama is not running or wrong URL. Start it with `ollama serve`, check `curl http://localhost:11434/api/tags`, and confirm `OLLAMA_BASE_URL`. |
| Model error such as `model 'llama3.2' not found` | Pull the configured model: `ollama pull llama3.2` (or set `OLLAMA_MODEL`/`--model` to a model you have pulled, e.g. `ollama pull llama3.2` shown by `ollama list`). |
| `'langchain-ollama' package is not installed` | Activate your virtualenv and run `pip install -r requirements.txt`. |
| Very slow first run | Normal: the model loads into memory on first use. Reduce load with a smaller model (e.g. `--model llama3.2`) or raise `OLLAMA_TIMEOUT`. |
| Reviewer score is `0.0` with a warning in the log | The model did not reply in the requested `SCORE: …` format; the feedback text is still kept. A clearer-instruction model usually fixes this. |
| No Ollama available at all (e.g. CI/sandbox) | Run the tests (`python -m pytest tests/ -v`) or the labelled offline demo (`python app.py --mock "<topic>"`). Mock output must not be presented as real AI output. |
| `ModuleNotFoundError` for `graph`/`config` when running tests | Run commands from the project root (the folder containing `app.py`). |

## 17. Design notes & limitations

- Transitions are intentionally **fixed**: no conditional edges, loops, or
  extra agents, per the assignment. The Reviewer scores the draft; it does
  not auto-revise it (`revision_count` simply records that one review ran).
- Evidence quality depends entirely on the local model — there is no web
  search or retrieval, and prompts instruct the model not to invent
  citations/statistics.
- Requires a machine able to run Ollama + the chosen model; `--mock` exists
  only for tests/offline demonstration and is labelled as such everywhere it
  is used.
