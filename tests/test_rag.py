from pathlib import Path

import numpy as np
import pytest

from rag.answer import build_prompt
from rag.chunking import Chunk, chunk_text, load_corpus
from rag.embeddings import HashingEmbedder
from rag.evaluate import EvalItem, evaluate, is_relevant, load_eval
from rag.rerank import LexicalReranker, LLMReranker
from rag.retrieval import Retriever, VectorIndex, reciprocal_rank_fusion

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "data" / "docs"


def test_chunks_respect_size_and_headings():
    text = "# A\n\n" + ("Sentence one is here. " * 40) + "\n\n# B\n\nShort para."
    chunks = chunk_text(text, "doc.md", chunk_size=200, overlap=40)
    assert len(chunks) > 2
    assert all(len(c.text) <= 260 for c in chunks)
    assert chunks[-1].heading == "B" and chunks[-1].text == "Short para."
    assert len({c.id for c in chunks}) == len(chunks)


def test_overlap_must_be_smaller_than_size():
    with pytest.raises(ValueError):
        chunk_text("x", "d", chunk_size=100, overlap=100)


def test_embeddings_are_normalised_and_deterministic():
    e = HashingEmbedder(dim=256)
    a = e.embed(["rolling back a deploy", "rolling back a deploy"])
    assert np.allclose(np.linalg.norm(a, axis=1), 1.0)
    assert np.allclose(a[0], a[1])


def test_similar_text_scores_higher():
    e = HashingEmbedder()
    q, near, far = e.embed(["database backup restore", "restore the database from backup", "slack channel etiquette"])
    assert q @ near > q @ far


def test_rrf_rewards_agreement():
    a, b, c = (Chunk(id=x, source="s", text=x) for x in "abc")
    fused = reciprocal_rank_fusion([[(a, 1), (b, 1)], [(b, 1), (c, 1)]])
    assert fused[0][0].id == "b"


def test_index_roundtrip(tmp_path):
    idx = VectorIndex(HashingEmbedder())
    idx.add(load_corpus(DOCS))
    idx.save(tmp_path)
    again = VectorIndex.load(tmp_path, HashingEmbedder())
    assert len(again.chunks) == len(idx.chunks)
    assert again.search("canary release traffic", 1)[0][0].source == "deployments.md"


@pytest.mark.parametrize("mode", ["dense", "bm25", "hybrid"])
def test_eval_meets_quality_bar(mode):
    idx = VectorIndex(HashingEmbedder())
    idx.add(load_corpus(DOCS))
    report = evaluate(Retriever(idx, mode), load_eval(ROOT / "data" / "eval.jsonl"))
    assert report["recall@5"] >= 0.85, report
    assert 0 < report["mrr"] <= 1


def test_relevance_is_chunking_independent():
    item = EvalItem("q", "x.md", "Seven  Years")
    assert is_relevant(Chunk("x.md#3", "x.md", "kept for seven years total"), item)
    assert not is_relevant(Chunk("y.md#0", "y.md", "kept for seven years"), item)


def test_lexical_reranker_prefers_covering_chunk():
    good = Chunk("1", "s", "Database passwords rotate every 90 days.")
    bad = Chunk("2", "s", "Slack is used for chat.")
    ranked = LexicalReranker().rerank("how often do database passwords rotate", [bad, good])
    assert ranked[0][0].id == "1"


def test_llm_reranker_parses_scores_and_falls_back():
    chunks = [Chunk(str(i), "s", f"t{i}") for i in range(3)]
    ranked = LLMReranker(complete=lambda *a, **k: '{"scores": [1, 9, 4]}').rerank("q", chunks)
    assert [c.id for c, _ in ranked] == ["1", "2", "0"]
    fallback = LLMReranker(complete=lambda *a, **k: "not json").rerank("q", chunks)
    assert [c.id for c, _ in fallback] == ["0", "1", "2"]


def test_prompt_numbers_sources():
    p = build_prompt("q?", [Chunk("a", "one.md", "alpha"), Chunk("b", "two.md", "beta")])
    assert "[1] (one.md) alpha" in p and "[2] (two.md) beta" in p
