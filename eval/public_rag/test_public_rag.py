#!/usr/bin/env python3
"""Unit tests for eval/public_rag adapters, safety checks, timing separation, cache keys, chunking, and metrics."""
from __future__ import annotations

import stat
import time
import zipfile
from pathlib import Path

import numpy as np
import pytest

from eval.public_rag.audit_datasets import build_doc_grouped_split
from eval.public_rag.chunking import (
    build_chunks_for_corpus,
    chunk_fixed_window,
    chunk_title_paragraph,
    context_contains_answer,
    dedup_by_parent_doc,
)
from eval.public_rag.common import (
    QueryEmbedder,
    SQLiteFTS5BM25,
    build_embedding_cache_key,
    compute_corpus_sha256,
    compute_rank_metrics,
    compute_transitions,
    lexical_overlap,
    overlap_bucket,
    rrf_fuse,
)
from eval.public_rag.fetch_and_verify import safe_extract_zip
from eval.public_rag.run_metarag_eval import build_query_input


def test_safe_extract_zip_rejects_path_traversal(tmp_path: Path) -> None:
    zpath = tmp_path / "evil.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("../escape.txt", "bad")
    with pytest.raises(ValueError, match="Unsafe zip member"):
        safe_extract_zip(zpath, tmp_path / "out")


def test_safe_extract_zip_rejects_symlink(tmp_path: Path) -> None:
    zpath = tmp_path / "sym.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zi = zipfile.ZipInfo("link.txt")
        zi.external_attr = (stat.S_IFLNK | 0o777) << 16
        zf.writestr(zi, "/etc/passwd")
    with pytest.raises(ValueError, match="symlink"):
        safe_extract_zip(zpath, tmp_path / "out")


def test_metarag_query_input_excludes_target_and_bm25_excludes_known_context(tmp_path: Path) -> None:
    item = {
        "query": "Horizontally scalable request layer",
        "query_context": "Communication goes through environmentd.",
        "target_issue_url": "https://github.com/org/repo/issues/99999",
        "answer_document_id": "doc_target",
        "reference_answer": "SECRET_REF_ANSWER",
        "silver_evidence_path": ["doc_target"],
        "known_context_document_ids": ["doc_known"],
    }
    q = build_query_input(item)
    assert "SECRET_REF_ANSWER" not in q
    assert "99999" not in q
    assert "doc_target" not in q

    idx = SQLiteFTS5BM25(tmp_path / "bm25.sqlite")
    idx.build([
        ("doc_known", "Horizontally scalable request layer environmentd communication"),
        ("doc_target", "Horizontally scalable request layer pgwired proxy"),
    ])
    try:
        res = idx.search(q, top_k=5, exclude_ids={"doc_known"})
        ids = [d for d, _ in res]
        assert "doc_known" not in ids
        assert "doc_target" in ids
    finally:
        idx.close()


def test_doc_grouped_split_has_zero_doc_overlap_and_is_deterministic() -> None:
    recs = [
        {"id": f"Q{i}", "is_impossible": False, "contexts": [{"filename": f"doc_{i // 2}.txt"}]}
        for i in range(20)
    ] + [{"id": f"U{i}", "is_impossible": True, "contexts": []} for i in range(10)]
    s1 = build_doc_grouped_split(recs, dev_ratio=0.2, seed=42)
    s2 = build_doc_grouped_split(recs, dev_ratio=0.2, seed=42)
    assert s1 == s2
    dev_set = set(s1["dev_ids"])
    eval_set = set(s1["eval_ids"])
    assert not (dev_set & eval_set)
    doc_of = {r["id"]: r["contexts"][0]["filename"] for r in recs if not r["is_impossible"]}
    dev_docs = {doc_of[q] for q in dev_set if q in doc_of}
    eval_docs = {doc_of[q] for q in eval_set if q in doc_of}
    assert not (dev_docs & eval_docs)


def test_rrf_rank_metrics_and_transitions() -> None:
    fused = rrf_fuse([[("d1", 10.0), ("d2", 5.0)], [("d2", 0.9), ("d3", 0.8)]], rrf_k=60, top_k=3)
    assert fused[0][0] == "d2"
    m = compute_rank_metrics(["d2", "d1", "d3"], {"d1"})
    assert m["first_rank"] == 2
    assert m["recall_at_5"] == 1.0
    assert m["mrr_at_10"] == 0.5
    assert overlap_bucket(lexical_overlap("gateway timeout error", "gateway timeout occurred")) == "high (>=0.45)"

    tr = compute_transitions(
        [{"id": "q1", "recall_at_10": 0.0, "first_rank": None}, {"id": "q2", "recall_at_10": 1.0, "first_rank": 1}],
        [{"id": "q1", "recall_at_10": 1.0, "first_rank": 3}, {"id": "q2", "recall_at_10": 0.0, "first_rank": None}],
    )
    assert tr["improved_count"] == 1 and tr["regressed_count"] == 1 and tr["net_delta"] == 0


def test_query_embedder_explicitly_separates_cache_hit_and_encode_timing() -> None:
    calls = 0

    def fake_embed(txt: str) -> np.ndarray:
        nonlocal calls
        calls += 1
        time.sleep(0.005)
        return np.ones(4, dtype=np.float32)

    qe = QueryEmbedder(fake_embed)
    first = qe.encode("q1", "hello world")
    assert first.cache_hit is False
    assert first.query_embed_ms >= 3.0
    assert first.real_query_embed_ms == first.query_embed_ms
    assert calls == 1

    second = qe.encode("q1", "hello world")
    assert second.cache_hit is True
    assert second.query_embed_ms == 0.0
    assert second.real_query_embed_ms == first.real_query_embed_ms
    assert calls == 1


def test_full_corpus_hash_and_cache_key_invalidate_on_any_change() -> None:
    h1 = compute_corpus_sha256(["d1", "d2"], ["alpha", "beta"])
    h2 = compute_corpus_sha256(["d1", "d2"], ["alpha", "beta_edited"])
    assert h1 != h2

    k_base = build_embedding_cache_key(
        corpus_sha256=h1, model_sha256="m_sha_1", preprocessing_config={"strategy": "fixed_window", "window": 2000}
    )
    k_text = build_embedding_cache_key(
        corpus_sha256=h2, model_sha256="m_sha_1", preprocessing_config={"strategy": "fixed_window", "window": 2000}
    )
    k_model = build_embedding_cache_key(
        corpus_sha256=h1, model_sha256="m_sha_2", preprocessing_config={"strategy": "fixed_window", "window": 2000}
    )
    k_cfg = build_embedding_cache_key(
        corpus_sha256=h1, model_sha256="m_sha_1", preprocessing_config={"strategy": "title_paragraph", "window": 2000}
    )
    assert len({k_base, k_text, k_model, k_cfg}) == 4


def test_chunking_offsets_parent_dedup_and_answer_containment() -> None:
    doc = "Title: IBM Test\n\n" + ("A" * 1200) + "\n\n" + ("B" * 1200) + "\n\nFinal fix: run streamtool setvar."
    fw = chunk_fixed_window("doc1.txt", doc, window_chars=1500, overlap_chars=200, max_chunks=5)
    assert len(fw) >= 2
    assert fw[0].char_start == 0 and fw[0].char_end == 1500
    assert fw[1].char_start == 1300
    assert fw[0].text == doc[fw[0].char_start : fw[0].char_end]

    tp = chunk_title_paragraph("doc1.txt", doc, max_chars=1500, max_chunks=5)
    assert len(tp) >= 2
    assert tp[1].text.startswith("Title: IBM Test")

    corpus_chunks = build_chunks_for_corpus({"doc1.txt": doc, "doc2.txt": "Short doc"}, strategy="fixed_window", window_chars=1500, overlap_chars=200)
    lookup = {c.chunk_id: c for c in corpus_chunks}
    deduped = dedup_by_parent_doc(
        [("doc1.txt::c1", 0.9), ("doc1.txt::c0", 0.8), ("doc2.txt::c0", 0.7)],
        lookup,
        top_k_docs=5,
    )
    assert [d["parent_doc_id"] for d in deduped] == ["doc1.txt", "doc2.txt"]
    assert deduped[0]["chunk_id"] == "doc1.txt::c1"

    assert context_contains_answer([fw[-1].text], "run   streamtool\nsetvar.") is True
    assert context_contains_answer([fw[0].text], "run streamtool setvar.") is False


def test_evaluation_paths_follow_local_settings(tmp_path, monkeypatch):
    import runpy

    from eval.public_rag import eval_paths

    monkeypatch.setenv("RAG_EVAL_DATA", str(tmp_path / "datasets"))
    monkeypatch.setenv("RAG_EVAL_REPORTS", str(tmp_path / "results"))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    config = runpy.run_path(eval_paths.__file__)
    assert config["DATA"] == tmp_path / "datasets"
    assert config["REPORTS"] == tmp_path / "results"
    assert config["BGE"].is_relative_to(tmp_path / "hf/hub")
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "snapshots"))
    override = runpy.run_path(eval_paths.__file__)
    assert override["RERANK"].is_relative_to(tmp_path / "snapshots")
