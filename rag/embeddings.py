"""Embedding backends.

* `HashingEmbedder` — deterministic, dependency-free (word + char n-gram feature hashing).
  Used by default and in CI so the whole pipeline runs offline.
* `VoyageEmbedder` — production-grade dense embeddings via the Voyage AI API.
* `SentenceTransformerEmbedder` — local open-source model (e.g. all-MiniLM-L6-v2).
"""
from __future__ import annotations

import hashlib
import os
import re
from typing import Protocol

import numpy as np

_WORD_RE = re.compile(r"[a-z0-9]+")
_STOP = {
    "the", "a", "an", "of", "to", "and", "or", "in", "on", "for", "is", "are", "be", "by", "with",
    "what", "how", "when", "who", "which", "does", "do", "it", "that", "this", "as", "at", "can",
    "we", "our", "should", "must", "if", "from", "into", "after", "before", "long", "much", "many",
}


class Embedder(Protocol):
    name: str

    def embed(self, texts: list[str], *, query: bool = False) -> np.ndarray: ...


def tokenize(text: str) -> list[str]:
    return [t for t in _WORD_RE.findall(text.lower()) if t not in _STOP]


def _stem(tok: str) -> str:
    for suf in ("ing", "ed", "es", "s"):
        if tok.endswith(suf) and len(tok) - len(suf) >= 3:
            return tok[: -len(suf)]
    return tok


class HashingEmbedder:
    """Sparse lexical features hashed into a dense, L2-normalised vector."""

    def __init__(self, dim: int = 2048):
        self.dim = dim
        self.name = f"hashing-{dim}"

    def _bucket(self, feature: str) -> tuple[int, float]:
        h = int.from_bytes(hashlib.blake2b(feature.encode(), digest_size=8).digest(), "little")
        return h % self.dim, 1.0 if (h >> 63) & 1 else -1.0

    def embed(self, texts: list[str], *, query: bool = False) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            toks = [_stem(t) for t in tokenize(text)]
            feats = toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
            for tok in toks:
                padded = f"<{tok}>"
                feats += [padded[j : j + 4] for j in range(max(1, len(padded) - 3))]
            for f in feats:
                idx, sign = self._bucket(f)
                out[i, idx] += sign
            norm = np.linalg.norm(out[i])
            if norm:
                out[i] /= norm
        return out


class VoyageEmbedder:
    def __init__(self, model: str = "voyage-3.5"):
        import voyageai  # optional dependency

        self.client = voyageai.Client(api_key=os.environ["VOYAGE_API_KEY"])
        self.model = model
        self.name = f"voyage-{model}"

    def embed(self, texts: list[str], *, query: bool = False) -> np.ndarray:
        vecs: list[list[float]] = []
        for i in range(0, len(texts), 128):
            res = self.client.embed(texts[i : i + 128], model=self.model, input_type="query" if query else "document")
            vecs.extend(res.embeddings)
        arr = np.asarray(vecs, dtype=np.float32)
        return arr / np.linalg.norm(arr, axis=1, keepdims=True)


class SentenceTransformerEmbedder:
    def __init__(self, model: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer  # optional dependency

        self.model = SentenceTransformer(model)
        self.name = f"st-{model.split('/')[-1]}"

    def embed(self, texts: list[str], *, query: bool = False) -> np.ndarray:
        return np.asarray(self.model.encode(texts, normalize_embeddings=True), dtype=np.float32)


def get_embedder(name: str = "hashing") -> Embedder:
    if name == "hashing":
        return HashingEmbedder()
    if name == "voyage":
        return VoyageEmbedder()
    if name.startswith("st"):
        return SentenceTransformerEmbedder()
    raise ValueError(f"unknown embedder {name!r}")
