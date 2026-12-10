"""Command line: rag ingest | ask | eval | sweep"""
from __future__ import annotations

import argparse
import json
import sys

from .answer import answer
from .chunking import load_corpus
from .embeddings import get_embedder
from .evaluate import evaluate, load_eval
from .rerank import LexicalReranker, LLMReranker
from .retrieval import Retriever, VectorIndex


def _reranker(name: str):
    if name == "lexical":
        return LexicalReranker()
    if name == "llm":
        return LLMReranker()
    return None


def build(docs: str, embedder: str, chunk_size: int, overlap: int) -> VectorIndex:
    idx = VectorIndex(get_embedder(embedder))
    idx.add(load_corpus(docs, chunk_size, overlap))
    return idx


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="rag", description="RAG system with retrieval evaluation")
    p.add_argument("--docs", default="data/docs")
    p.add_argument("--embedder", default="hashing", choices=["hashing", "voyage", "st"])
    p.add_argument("--chunk-size", type=int, default=600)
    p.add_argument("--overlap", type=int, default=100)
    p.add_argument("--mode", default="hybrid", choices=["dense", "bm25", "hybrid"])
    p.add_argument("--rerank", default="none", choices=["none", "lexical", "llm"])
    sub = p.add_subparsers(dest="cmd", required=True)

    ing = sub.add_parser("ingest", help="build and save the vector index")
    ing.add_argument("--out", default=".index")

    ask = sub.add_parser("ask", help="answer a question with citations (needs ANTHROPIC_API_KEY)")
    ask.add_argument("question")
    ask.add_argument("-k", type=int, default=4)
    ask.add_argument("--retrieve-only", action="store_true")

    ev = sub.add_parser("eval", help="recall@k and MRR on a labelled question set")
    ev.add_argument("--set", default="data/eval.jsonl")

    sw = sub.add_parser("sweep", help="compare retrieval configurations side by side")
    sw.add_argument("--set", default="data/eval.jsonl")

    a = p.parse_args(argv)

    if a.cmd == "ingest":
        idx = build(a.docs, a.embedder, a.chunk_size, a.overlap)
        idx.save(a.out)
        print(f"indexed {len(idx.chunks)} chunks with {idx.embedder.name} -> {a.out}")
        return 0

    if a.cmd == "ask":
        r = Retriever(build(a.docs, a.embedder, a.chunk_size, a.overlap), a.mode, _reranker(a.rerank))
        hits = r.retrieve(a.question, k=a.k)
        for i, (c, s) in enumerate(hits, 1):
            print(f"[{i}] {c.source} ({s:.3f}) {c.text[:120]}...")
        if not a.retrieve_only:
            print("\n" + answer(a.question, [c for c, _ in hits]))
        return 0

    items = load_eval(a.set)
    if a.cmd == "eval":
        r = Retriever(build(a.docs, a.embedder, a.chunk_size, a.overlap), a.mode, _reranker(a.rerank))
        print(json.dumps(evaluate(r, items), indent=2))
        return 0

    if a.cmd == "sweep":
        rows = []
        for size in (300, 600, 1000):
            idx = build(a.docs, a.embedder, size, min(a.overlap, size // 4))
            for mode in ("dense", "bm25", "hybrid"):
                for rr in ("none", "lexical"):
                    rep = evaluate(Retriever(idx, mode, _reranker(rr)), items)
                    rows.append((size, mode, rr, rep["recall@1"], rep["recall@3"], rep["recall@5"], rep["mrr"]))
        print(f"{'chunk':>5} {'mode':<7} {'rerank':<8} {'R@1':>5} {'R@3':>5} {'R@5':>5} {'MRR':>5}")
        for row in sorted(rows, key=lambda r: -r[-1]):
            print(f"{row[0]:>5} {row[1]:<7} {row[2]:<8} {row[3]:>5.2f} {row[4]:>5.2f} {row[5]:>5.2f} {row[6]:>5.2f}")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
