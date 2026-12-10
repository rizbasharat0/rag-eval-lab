"""Second-stage rerankers: score (query, chunk) pairs jointly instead of comparing vectors."""
from __future__ import annotations

import json
import re
from typing import Callable

from .chunking import Chunk
from .embeddings import _stem, tokenize


class LexicalReranker:
    """Offline reranker: weighted query-term coverage + phrase proximity. Fast and deterministic."""

    def rerank(self, query: str, chunks: list[Chunk]) -> list[tuple[Chunk, float]]:
        q = [_stem(t) for t in tokenize(query)]
        qset = set(q)
        bigrams = {f"{a} {b}" for a, b in zip(q, q[1:])}
        scored = []
        for c in chunks:
            toks = [_stem(t) for t in tokenize(f"{c.heading} {c.text}")]
            tset = set(toks)
            coverage = len(qset & tset) / max(1, len(qset))
            tb = {f"{a} {b}" for a, b in zip(toks, toks[1:])}
            phrase = len(bigrams & tb) / max(1, len(bigrams))
            head = len(qset & set(_stem(t) for t in tokenize(c.heading))) / max(1, len(qset))
            scored.append((c, 0.6 * coverage + 0.3 * phrase + 0.1 * head))
        return sorted(scored, key=lambda x: -x[1])


class LLMReranker:
    """Asks Claude to grade each candidate 0-10 for how well it answers the query (one batched call)."""

    def __init__(self, complete: Callable[..., str] | None = None):
        if complete is None:
            from .llm import complete as _complete

            complete = _complete
        self.complete = complete

    def rerank(self, query: str, chunks: list[Chunk]) -> list[tuple[Chunk, float]]:
        listing = "\n\n".join(f"[{i}] {c.text[:700]}" for i, c in enumerate(chunks))
        prompt = (
            f"Query: {query}\n\nPassages:\n{listing}\n\n"
            "Score each passage 0-10 for how directly it answers the query. "
            'Reply with JSON only: {"scores": [<score for passage 0>, <score for passage 1>, ...]}'
        )
        raw = self.complete(prompt, system="You are a precise relevance grader.", max_tokens=300)
        match = re.search(r"\{.*\}", raw, re.S)
        try:
            scores = json.loads(match.group(0))["scores"] if match else []
        except (json.JSONDecodeError, KeyError):
            scores = []
        if len(scores) != len(chunks):  # fall back to original order on a malformed reply
            scores = [len(chunks) - i for i in range(len(chunks))]
        return sorted(zip(chunks, map(float, scores)), key=lambda x: -x[1])
