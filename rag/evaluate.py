"""Retrieval evaluation: did the right chunk land in the top-k?

Each eval item names a source document and an evidence phrase. A retrieved chunk counts
as relevant when it comes from that document and contains the phrase — so labels stay
valid when you change chunk size or overlap.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .chunking import Chunk


@dataclass
class EvalItem:
    question: str
    source: str
    evidence: str


def load_eval(path: str | Path) -> list[EvalItem]:
    return [EvalItem(**json.loads(line)) for line in Path(path).read_text().splitlines() if line.strip()]


def _norm(s: str) -> str:
    return " ".join(s.lower().split())


def is_relevant(chunk: Chunk, item: EvalItem) -> bool:
    return chunk.source == item.source and _norm(item.evidence) in _norm(chunk.text)


def evaluate(retriever, items: list[EvalItem], ks: tuple[int, ...] = (1, 3, 5)) -> dict:
    max_k = max(ks)
    hits = {k: 0 for k in ks}
    rr_total = 0.0
    misses = []
    for item in items:
        results = retriever.retrieve(item.question, k=max_k)
        rank = next((i for i, (c, _) in enumerate(results) if is_relevant(c, item)), None)
        if rank is None:
            misses.append(item.question)
        else:
            rr_total += 1.0 / (rank + 1)
            for k in ks:
                if rank < k:
                    hits[k] += 1
    n = len(items)
    report = {f"recall@{k}": round(hits[k] / n, 3) for k in ks}
    report["mrr"] = round(rr_total / n, 3)
    report["n"] = n
    report["misses"] = misses
    return report
