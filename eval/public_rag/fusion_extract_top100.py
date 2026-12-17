#!/usr/bin/env python3
"""Step 1 of Antigravity-Fusion:
1. Verify existing Qwen3-Embedding-0.6B chunk matrix (145722x1024) & BM25 sqlite hashes/order.
2. Copy BM25 sqlite to a private read-only copy so original cache is never mutated.
3. Encode dev (182) & eval (728) queries ONCE via CUDA Qwen3-Embedding-0.6B with torch.cuda.synchronize().
4. Compute BM25 Top-100 and Dense Top-100 ONCE per query and save raw_top100_{dev,eval}.json.
5. Re-verify exact alignment against Phase 04 results (qwen3 dense_only, bm25_only, hybrid_rrf k=60).
"""
from __future__ import annotations

import json
import os
import shutil
import sqlite3
import sys
from pathlib import Path
from time import perf_counter
from typing import Any

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
sys.modules["scipy"] = None

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.public_rag.chunking import dedup_by_parent_doc
from eval.public_rag.common import build_embedding_cache_key, compute_corpus_sha256, dense_search, fts5_query, rrf_fuse
from eval.public_rag.phase04_chunking import build_phase04_chunks
from eval.public_rag.phase04_encoders import BGE_SMALL_SPEC, SafeGPUEncoder
from eval.public_rag.phase04_pipeline import build_model_specs, load_doc_map

DATA_DIR = Path("/usr/agent/Antigravity-PublicRAG-data/techqa")
SPLIT_FILE = Path("/usr/agent/Antigravity-PublicRAG-results/techqa_frozen_split.json")
PHASE04_CACHE = Path("/usr/agent/Antigravity-PublicRAG-data/phase04_cache")
PHASE04_RESULTS = Path("/usr/agent/Antigravity-Phase04-results")
FUSION_RESULTS = Path("/usr/agent/Antigravity-Fusion-results")

EXPECTED_CORPUS_SHA = "90c45f9be4bd90bbc581a76161591215819ebc35e0c040262ad72611b26d0e1a"
EXPECTED_QWEN_CACHE_KEY = "f3ee5e7b6c254f0973027c1858745d4b52acc2ac998d8b870b4fa56f6137a729"


def main() -> None:
    FUSION_RESULTS.mkdir(parents=True, exist_ok=True)
    ro_dir = FUSION_RESULTS / "cache_ro"
    ro_dir.mkdir(parents=True, exist_ok=True)

    # 1. Verify corpus chunks and hashes
    doc_map = load_doc_map()
    specs = build_model_specs()
    small_tok = SafeGPUEncoder(BGE_SMALL_SPEC, device="cpu").tokenizer
    chunks, cmeta = build_phase04_chunks(doc_map, "B_tok256_ov48", small_tokenizer=small_tok)
    assert len(chunks) == 145722, len(chunks)
    chunk_ids = [c.chunk_id for c in chunks]
    chunk_texts = [c.index_text for c in chunks]
    chunk_lookup = {c.chunk_id: c for c in chunks}
    corpus_sha = compute_corpus_sha256(chunk_ids, chunk_texts)
    assert corpus_sha == EXPECTED_CORPUS_SHA, (corpus_sha, EXPECTED_CORPUS_SHA)
    print(f"[verify] B_tok256_ov48 corpus verified: 145722 chunks, sha256={corpus_sha[:16]}", flush=True)

    # 2. Verify Qwen3 document matrix
    qwen_npy = PHASE04_CACHE / "emb_B_tok256_ov48_145722_qwen3_06b.npy"
    qwen_meta = json.loads((PHASE04_CACHE / "emb_B_tok256_ov48_145722_qwen3_06b.meta.json").read_text(encoding="utf-8"))
    qwen_spec = specs["qwen3_06b"]
    expected_key = build_embedding_cache_key(
        corpus_sha256=corpus_sha,
        model_sha256=qwen_meta["model_sha256"],
        preprocessing_config={
            "strategy": "B_tok256_ov48",
            "title_budget_tokens": 0,
            "max_chunks": None,
            "inference": qwen_spec.to_inference_config(),
        },
    )
    assert expected_key == EXPECTED_QWEN_CACHE_KEY == qwen_meta["cache_key"]
    emb_mat = np.load(qwen_npy)
    assert emb_mat.shape == (145722, 1024)
    print(f"[verify] Qwen3 doc vectors verified: shape={list(emb_mat.shape)} key={expected_key[:16]}", flush=True)

    # 3. Private read-only BM25 copy & check
    src_bm25 = PHASE04_CACHE / "bm25_B_tok256_ov48_145722.sqlite"
    dst_bm25 = ro_dir / "bm25_B_tok256_ov48_145722.sqlite"
    if not dst_bm25.exists() or dst_bm25.stat().st_size != src_bm25.stat().st_size:
        shutil.copy2(src_bm25, dst_bm25)
    conn = sqlite3.connect(f"file:{dst_bm25}?mode=ro", uri=True)
    bm25_sha = conn.execute("SELECT value FROM index_info WHERE key='corpus_sha256'").fetchone()[0]
    assert bm25_sha == corpus_sha, (bm25_sha, corpus_sha)
    print(f"[verify] BM25 sqlite private RO copy verified: sha256={bm25_sha[:16]}", flush=True)

    def bm25_search(query: str, top_k: int = 100) -> list[tuple[str, float]]:
        q = fts5_query(query)
        if not q:
            return []
        rows = conn.execute(
            "SELECT doc_id, bm25(docs_fts) AS rank FROM docs_fts WHERE docs_fts MATCH ? ORDER BY rank LIMIT ?",
            (q, top_k),
        ).fetchall()
        return [(r[0], -float(r[1])) for r in rows]

    # 4. Load splits & encode queries ONCE via CUDA Qwen3-Embedding-0.6B
    records = {r["id"]: r for r in json.loads((DATA_DIR / "train.json").read_text(encoding="utf-8"))}
    split_data = json.loads(SPLIT_FILE.read_text(encoding="utf-8"))

    qwen_enc = SafeGPUEncoder(qwen_spec)
    assert qwen_enc.safetensors_sha256 == qwen_meta["model_sha256"]
    try:
        # Warmup GPU once before measuring query latencies
        _ = qwen_enc.encode_query("Warmup query")

        for split_name in ("dev", "eval"):
            qids = split_data[f"{split_name}_ids"]
            q_vecs = np.zeros((len(qids), 1024), dtype=np.float32)
            q_meta: list[dict[str, Any]] = []
            top100_rows: list[dict[str, Any]] = []

            for i, qid in enumerate(qids):
                question = (records[qid].get("question") or "").strip()
                t_q0 = perf_counter()
                qvec, q_trunc = qwen_enc.encode_query(question)
                q_ms = (perf_counter() - t_q0) * 1000.0
                q_vecs[i] = qvec
                q_meta.append({"id": qid, "query_embed_ms": round(q_ms, 3), "query_truncated": q_trunc})

                t_b0 = perf_counter()
                b_res = bm25_search(question, top_k=100)
                bm25_ms = (perf_counter() - t_b0) * 1000.0

                t_d0 = perf_counter()
                d_res = dense_search(qvec, emb_mat, chunk_ids, top_k=100)
                dense_ms = (perf_counter() - t_d0) * 1000.0

                def _pack(res: list[tuple[str, float]]) -> list[dict[str, Any]]:
                    out = []
                    for rk, (cid, sc) in enumerate(res, start=1):
                        cr = chunk_lookup[cid]
                        out.append({
                            "rank": rk,
                            "chunk_id": cid,
                            "score": round(float(sc), 6),
                            "parent_doc_id": cr.parent_doc_id,
                            "char_start": cr.char_start,
                            "char_end": cr.char_end,
                            "tok_start": cr.tok_start,
                            "tok_end": cr.tok_end,
                        })
                    return out

                top100_rows.append({
                    "id": qid,
                    "split": split_name,
                    "query_embed_ms": round(q_ms, 3),
                    "bm25_ms": round(bm25_ms, 3),
                    "dense_ms": round(dense_ms, 3),
                    "bm25_top100": _pack(b_res),
                    "dense_top100": _pack(d_res),
                })

            np.save(FUSION_RESULTS / f"query_vectors_{split_name}_qwen3_06b.npy", q_vecs)
            (FUSION_RESULTS / f"query_meta_{split_name}.json").write_text(
                json.dumps(q_meta, indent=2) + "\n", encoding="utf-8"
            )
            (FUSION_RESULTS / f"raw_top100_{split_name}.json").write_text(
                json.dumps(top100_rows, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            print(f"[extract] Saved {split_name}: {len(top100_rows)} queries + Top-100 arms", flush=True)

            # 5. Baseline question-by-question alignment check against Phase 04
            p04_dense = {r["id"]: r for r in json.loads((PHASE04_RESULTS / f"cases_{split_name}_B_tok256_ov48_qwen3_06b_dense_only.json").read_text())}
            p04_hyb = {r["id"]: r for r in json.loads((PHASE04_RESULTS / f"cases_{split_name}_B_tok256_ov48_qwen3_06b_hybrid_rrf.json").read_text())}
            p04_bm25 = {r["id"]: r for r in json.loads((PHASE04_RESULTS / f"cases_{split_name}_B_tok256_ov48_bge_small_bm25_only.json").read_text())}

            diff_dense = 0
            diff_bm25 = 0
            diff_hyb = 0
            for row in top100_rows:
                qid = row["id"]
                d_list = [(x["chunk_id"], x["score"]) for x in row["dense_top100"]]
                b_list = [(x["chunk_id"], x["score"]) for x in row["bm25_top100"]]
                d_top10 = [d["parent_doc_id"] for d in dedup_by_parent_doc(d_list, chunk_lookup, top_k_docs=10)]
                b_top10 = [d["parent_doc_id"] for d in dedup_by_parent_doc(b_list, chunk_lookup, top_k_docs=10)]
                fused = rrf_fuse([b_list, d_list], rrf_k=60, top_k=200)
                h_top10 = [d["parent_doc_id"] for d in dedup_by_parent_doc(fused, chunk_lookup, top_k_docs=10)]
                if d_top10 != p04_dense[qid]["top10_doc_ids"]:
                    diff_dense += 1
                if b_top10 != p04_bm25[qid]["top10_doc_ids"]:
                    diff_bm25 += 1
                if h_top10 != p04_hyb[qid]["top10_doc_ids"]:
                    diff_hyb += 1
            print(f"[align] {split_name} top10_doc_ids diffs vs Phase04: dense={diff_dense} bm25={diff_bm25} hybrid_rrf_k60={diff_hyb}", flush=True)
    finally:
        qwen_enc.close()
        conn.close()


if __name__ == "__main__":
    main()
