"""Command-line entry point for the LangGraph Researcher-Writer-Reviewer workflow.

Usage:
    python app.py                                  # prompts for a topic, uses Ollama
    python app.py "Artificial intelligence in healthcare"
    python app.py --topic "Climate change" --model llama3.2
    python app.py --mock "Any topic"               # offline demo, NO real model invoked

The LangGraph workflow in ``graph.py`` performs the actual execution; this
module only collects input, configures logging, invokes the compiled graph,
and prints the final state.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys

from agents.mock_llm import DeterministicMockLLM
from config import load_settings, with_overrides
from graph import build_workflow
from state import WorkflowState, create_initial_state

logger = logging.getLogger(__name__)


def setup_logging() -> None:
    """Configure readable workflow logging via Python's standard logging module."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%H:%M:%S",
    )


def print_final_report(final_state: WorkflowState) -> None:
    """Print the final shared state and the generated answer in readable sections."""
    draft = final_state.get("draft", "")

    def section(title: str, body: str) -> None:
        print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")
        print(body if body else "(empty)")

    section("TOPIC", str(final_state.get("topic", "")))
    section("RESEARCH EVIDENCE", str(final_state.get("evidence", "")))
    section("GENERATED DRAFT (WRITER)", str(draft))
    section("REVIEW FEEDBACK (REVIEWER)", str(final_state.get("feedback", "")))

    print(f"\n{'=' * 70}\nREVIEW SUMMARY\n{'=' * 70}")
    print(f"Review Score:   {final_state.get('score', 0.0)} / 10")
    print(f"Revision Count: {final_state.get('revision_count', 0)}")
    print(f"Final Status:   {final_state.get('status', '')}")

    section("FINAL SHARED WORKFLOW STATE", json.dumps(dict(final_state), indent=2, default=str))
    section("COMPLETE FINAL ANSWER", str(draft))


def _troubleshooting_hint(model: str, base_url: str) -> str:
    return (
        "How to resolve:\n"
        "  1. Install Ollama: https://ollama.com/download\n"
        "  2. Start it:       ollama serve\n"
        f"  3. Pull the model: ollama pull {model}\n"
        f"  4. Verify:         curl {base_url}/api/tags\n"
        "  5. Or set OLLAMA_MODEL / OLLAMA_BASE_URL (see .env.example),\n"
        "     or run an explicitly-labelled offline demo with: python app.py --mock \"<topic>\""
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="LangGraph Researcher -> Writer -> Reviewer workflow (Ollama-backed)."
    )
    parser.add_argument("topic_positional", nargs="?", help="Research topic (positional).")
    parser.add_argument("--topic", dest="topic", default=None, help="Research topic.")
    parser.add_argument("--model", default=None, help="Ollama model name (default: OLLAMA_MODEL or llama3.2).")
    parser.add_argument("--base-url", default=None, help="Ollama base URL (default: OLLAMA_BASE_URL or http://localhost:11434).")
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Use a deterministic mock LLM instead of Ollama (offline demo/tests only; clearly labelled).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    setup_logging()

    topic = (args.topic or args.topic_positional or "").strip()
    if not topic:
        topic = input("Enter a research topic: ").strip()
    if not topic:
        print("Error: a non-empty research topic is required.", file=sys.stderr)
        return 2

    settings = with_overrides(load_settings(), model=args.model, base_url=args.base_url)

    logger.info("[START] Workflow initialized")
    if args.mock:
        print(
            "[MOCK] --mock mode: using a deterministic mock LLM. "
            "No real Ollama model was invoked; do not present this output as AI-generated."
        )
        llm: object = DeterministicMockLLM()
    else:
        logger.info("[START] Using Ollama model '%s' at %s", settings.ollama_model, settings.ollama_base_url)
        llm = None  # build_workflow creates a ChatOllama client per node

    try:
        workflow = build_workflow(llm=llm, settings=settings)
        initial_state = create_initial_state(topic)
        final_state: WorkflowState = workflow.invoke(initial_state)
    except RuntimeError as exc:
        logger.error("[END] Workflow failed: %s", exc)
        print(f"\nError: {exc}\n\n{_troubleshooting_hint(settings.ollama_model, settings.ollama_base_url)}", file=sys.stderr)
        return 1
    except Exception as exc:  # unexpected failure: log with traceback for debugging
        logger.exception("[END] Workflow failed with an unexpected error")
        print(f"\nError: {exc}\n\n{_troubleshooting_hint(settings.ollama_model, settings.ollama_base_url)}", file=sys.stderr)
        return 1

    logger.info("[END] Workflow completed successfully")
    print_final_report(final_state)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
