"""Grounded answer generation with inline citations."""
from __future__ import annotations

from typing import Callable

from .chunking import Chunk

SYSTEM = (
    "Answer only from the provided context. Cite sources inline like [1]. "
    "If the context does not contain the answer, say you don't know."
)


def build_prompt(question: str, chunks: list[Chunk]) -> str:
    ctx = "\n\n".join(f"[{i + 1}] ({c.source}) {c.text}" for i, c in enumerate(chunks))
    return f"Context:\n{ctx}\n\nQuestion: {question}"


def answer(question: str, chunks: list[Chunk], complete: Callable[..., str] | None = None) -> str:
    if complete is None:
        from .llm import complete as _complete

        complete = _complete
    return complete(build_prompt(question, chunks), system=SYSTEM)
