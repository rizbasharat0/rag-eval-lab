# rag-eval-lab

A retrieval-augmented generation (RAG) system for answering questions over internal runbooks. It is built around one idea: **measure retrieval before you tune it.**

- **Chunking**: splits text along headings, paragraphs and sentences, with overlap between chunks
- **Embeddings**: you can swap the backend: Voyage AI, a local sentence-transformers model, or a feature-hashing embedder that has no dependencies (used offline and in CI)
- **Hybrid retrieval**: dense vector search plus BM25 keyword search, merged with Reciprocal Rank Fusion
- **Reranking**: a second stage that scores the candidates again, either with Claude grading them (`llm`) or with a fast lexical scorer (`lexical`)
- **Retrieval evaluation**: recall@1/3/5 and MRR on a labelled question set, plus a sweep that compares chunk size, retrieval mode and reranker side by side
- **Grounded answers**: Claude answers only from the retrieved chunks and cites them as [1], [2]

```
question ─► dense search ─┐
                          ├─► RRF fusion ─► (rerank) ─► top-k chunks ─► Claude ─► cited answer
question ─► BM25 search ──┘
```

## Quick start

```bash
pip install -e ".[dev]"
python -m rag eval                      # recall@k / MRR for the default config
python -m rag sweep                     # compare 18 retrieval configurations
python -m rag ask "Can I deploy on Friday evening?" --retrieve-only
export ANTHROPIC_API_KEY=...            # then drop --retrieve-only to get a cited answer
python -m rag --rerank llm eval         # Claude as the reranker
python -m rag --embedder voyage eval    # needs pip install ".[voyage]" and VOYAGE_API_KEY
```

## Evaluation set

`data/eval.jsonl` holds 26 questions over the sample runbooks in `data/docs/`. The questions are deliberately worded differently from the source text, for example "Can I ship to production on Friday evening?" versus "no production deploy after 16:00 on Fridays". Each label names the source file and an evidence phrase rather than a chunk id, so the labels stay valid when you change chunk size or overlap.

Results from the offline hashing embedder (`python -m rag sweep`):

| config | R@1 | R@3 | R@5 | MRR |
|---|---|---|---|---|
| hybrid, no rerank | 0.77 | 0.92 | 0.96 | 0.85 |
| dense only | 0.73 | 0.96 | 0.96 | 0.83 |
| BM25 only | 0.73 | 0.92 | 0.92 | 0.83 |
| hybrid + lexical rerank | 0.73 | 0.92 | 0.92 | 0.82 |

What the evals showed: hybrid retrieval gave the best top-1 accuracy. The lexical reranker made results slightly *worse*, so it is off by default. Without the eval harness that regression would have gone unnoticed.

## Layout

```
rag/chunking.py     heading-aware chunker with overlap
rag/embeddings.py   hashing / Voyage / sentence-transformers backends
rag/retrieval.py    vector index (save/load), BM25 index, RRF, Retriever
rag/rerank.py       lexical and Claude-graded rerankers
rag/evaluate.py     recall@k, MRR, misses
rag/answer.py       cited answer generation
rag/cli.py          ingest | ask | eval | sweep
tests/              13 pytest tests, including a quality bar on recall@5
```
