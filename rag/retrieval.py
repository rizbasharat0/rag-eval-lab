"""Vector index, BM25 keyword index, and hybrid retrieval with Reciprocal Rank Fusion."""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from .chunking import Chunk
from .embeddings import Embedder, _stem, tokenize


class VectorIndex:
    def __init__(self, embedder: Embedder):
        self.embedder = embedder
        self.chunks: list[Chunk] = []
        self.matrix = np.zeros((0, 0), dtype=np.float32)

    def add(self, chunks: list[Chunk]) -> None:
        texts = [f"{c.heading}\n{c.text}" if c.heading else c.text for c in chunks]
        vecs = self.embedder.embed(texts)
        self.chunks.extend(chunks)
        self.matrix = vecs if self.matrix.size == 0 else np.vstack([self.matrix, vecs])

    def search(self, query: str, k: int = 5) -> list[tuple[Chunk, float]]:
        q = self.embedder.embed([query], query=True)[0]
        scores = self.matrix @ q
        top = np.argsort(-scores)[:k]
        return [(self.chunks[i], float(scores[i])) for i in top]

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        np.save(path / "vectors.npy", self.matrix)
        (path / "chunks.json").write_text(
            json.dumps({"embedder": self.embedder.name, "chunks": [asdict(c) for c in self.chunks]}, indent=1)
        )

    @classmethod
    def load(cls, path: str | Path, embedder: Embedder) -> "VectorIndex":
        path = Path(path)
        meta = json.loads((path / "chunks.json").read_text())
        if meta["embedder"] != embedder.name:
            raise ValueError(f"index built with {meta['embedder']}, not {embedder.name}")
        idx = cls(embedder)
        idx.chunks = [Chunk(**c) for c in meta["chunks"]]
        idx.matrix = np.load(path / "vectors.npy")
        return idx


class BM25Index:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.bm25 = BM25Okapi([self._toks(f"{c.heading} {c.text}") for c in chunks])

    @staticmethod
    def _toks(text: str) -> list[str]:
        return [_stem(t) for t in tokenize(text)] or ["_"]

    def search(self, query: str, k: int = 5) -> list[tuple[Chunk, float]]:
        scores = self.bm25.get_scores(self._toks(query))
        top = np.argsort(-scores)[:k]
        return [(self.chunks[i], float(scores[i])) for i in top]


def reciprocal_rank_fusion(rankings: list[list[tuple[Chunk, float]]], k: int = 60) -> list[tuple[Chunk, float]]:
    """Combine ranked lists without needing comparable scores: score = sum 1/(k + rank)."""
    fused: dict[str, float] = {}
    by_id: dict[str, Chunk] = {}
    for ranking in rankings:
        for rank, (chunk, _) in enumerate(ranking):
            fused[chunk.id] = fused.get(chunk.id, 0.0) + 1.0 / (k + rank + 1)
            by_id[chunk.id] = chunk
    return sorted(((by_id[i], s) for i, s in fused.items()), key=lambda x: -x[1])


class Retriever:
    """mode: 'dense' | 'bm25' | 'hybrid'. Optionally reranks the top `candidates` results."""

    def __init__(self, vector: VectorIndex, mode: str = "hybrid", reranker=None, candidates: int = 20):
        self.vector = vector
        self.bm25 = BM25Index(vector.chunks)
        self.mode = mode
        self.reranker = reranker
        self.candidates = candidates

    def retrieve(self, query: str, k: int = 5) -> list[tuple[Chunk, float]]:
        n = max(k, self.candidates) if self.reranker else k
        if self.mode == "dense":
            results = self.vector.search(query, n)
        elif self.mode == "bm25":
            results = self.bm25.search(query, n)
        elif self.mode == "hybrid":
            results = reciprocal_rank_fusion([self.vector.search(query, n), self.bm25.search(query, n)])[:n]
        else:
            raise ValueError(self.mode)
        if self.reranker:
            results = self.reranker.rerank(query, [c for c, _ in results])
        return results[:k]
