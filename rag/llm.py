"""Thin wrapper around the Anthropic Messages API."""
from __future__ import annotations

import os

DEFAULT_MODEL = os.environ.get("RAG_MODEL", "claude-sonnet-4-5")


def complete(prompt: str, system: str = "", max_tokens: int = 800, model: str = DEFAULT_MODEL) -> str:
    import anthropic

    client = anthropic.Anthropic()
    msg = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        system=system,
        messages=[{"role": "user", "content": prompt}],
    )
    return "".join(block.text for block in msg.content if block.type == "text")
