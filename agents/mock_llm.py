"""A deterministic, offline stand-in LLM used only for tests and ``--mock`` demos.

This class mimics the minimal ``ChatOllama`` interface used by the nodes
(``invoke(prompt) -> object with .content``). It is *explicitly* a mock:
``app.py --mock`` prints a warning that no real Ollama model was invoked,
and the automated tests use it so they can run without an Ollama server.

Responses are chosen by the agent marker in each prompt
(``RESEARCHER`` / ``WRITER`` / ``REVIEWER``), and the topic is parsed from
the prompt so the demo output is coherent for any topic.
"""

from __future__ import annotations

import re


class _MockMessage:
    """Minimal message object with a ``content`` attribute, like AIMessage."""

    def __init__(self, content: str):
        self.content = content


def _extract_topic(prompt: str) -> str:
    match = re.search(r"Topic:\s*(.+)", prompt)
    if match:
        return match.group(1).strip()
    return "the given topic"


class DeterministicMockLLM:
    """Deterministic fake LLM that records every invocation."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.kinds: list[str] = []

    def invoke(self, prompt: str) -> _MockMessage:
        text = str(prompt)
        self.calls.append(text)
        topic = _extract_topic(text)
        upper = text.upper()

        # Order matters: later prompts mention earlier agents, so match the
        # full "You are the X agent" instruction line, most specific first.
        if "YOU ARE THE REVIEWER AGENT" in upper:
            self.kinds.append("reviewer")
            return _MockMessage(
                "SCORE: 8.5\n"
                "FEEDBACK: The draft is relevant to the topic, clearly structured, "
                "and consistent with the research evidence. It could be strengthened "
                "with one concrete example and a brief note on limitations."
            )
        if "YOU ARE THE WRITER AGENT" in upper:
            self.kinds.append("writer")
            return _MockMessage(
                f"# {topic}\n\n"
                "## Introduction\n"
                f"This answer summarises what the available evidence says about {topic}.\n\n"
                "## Key points\n"
                f"- The evidence identifies the main concepts, benefits, and challenges "
                f"associated with {topic}.\n"
                "- The points below follow directly from the research notes rather "
                "than from unsupported claims.\n\n"
                "## Conclusion\n"
                f"In short, the evidence gives a clear, balanced picture of {topic}; "
                "the reviewer feedback should be used to refine emphasis and examples."
            )
        # Default: researcher prompt.
        self.kinds.append("researcher")
        return _MockMessage(
            f"Evidence about {topic}:\n"
            f"- Key concept: {topic} refers to an important area with several "
            "identifiable components and practical applications.\n"
            "- Benefit: it can improve decision-making and outcomes when applied "
            "with reliable data and clear goals.\n"
            "- Challenge: results depend on data quality, context, and responsible "
            "use; claims should be checked against sources.\n"
            "- Open question: the strength of evidence varies by setting, so "
            "conclusions should state their scope."
        )
