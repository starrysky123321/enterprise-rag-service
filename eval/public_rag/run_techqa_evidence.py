#!/usr/bin/env python3
"""TechQA Chunking & Evidence Containment Benchmark (truncated_2400 vs fixed_window vs title_paragraph).

- Same chunk texts indexed by both BM25 and BGE under each strategy.
- Parent-document deduplication preserving each parent's highest-ranked chunk & exact char offsets.
- Uniform final context budget (top 5 deduplicated parent docs, each <= 2,000 chars, total <= 10,000 chars).
- Strictly separates query_embed_cache_hit, query_embed_ms, retrieval_ms, end_to_end_ms, cold_end_to_end_ms.
- Post-hoc evaluation of normalized reference answer containment in actual extractor context (NEVER used in retrieval/selection).
- Separately reports dev, eval, and the answer_only_after_2000 subset.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.public_rag.chunking import (
    ChunkRecord,
    build_chunks_for_corpus,
    context_contains_answer,
    dedup_by_parent_doc,
    normalize_text,
)
from eval.public_rag.common import (
    OfflineMLWorker,
    QueryEmbedder,
    SQLiteFTS5BM25,
    build_embedding_cache_key,
    compute_corpus_sha256,
    compute_rank_metrics,
    compute_transitions,
    dense_search,
    evaluate_extractive_answer,
    lexical_overlap,
    overlap_bucket,
    pct,
    rrf_fuse,
)

DATA_DIR = Path("/usr/agent/Antigravity-PublicRAG-data/techqa")
CACHE_DIR = Path("/usr/agent/Antigravity-PublicRAG-data/embeddings_cache")
SPLIT_FILE = Path("/usr/agent/Antigravity-PublicRAG-results/techqa_frozen_split.json")
RESULTS_DIR = Path("/usr/agent/Antigravity-Evidence-results")

CHUNK_CANDIDATE_K = 100
RRF_K = 60
TOP_K_DOCS = 10
EXTRACTOR_TOP_DOCS = 5
EXTRACTOR_MAX_PASSAGE_CHARS = 2000


def load_doc_map() -> dict[str, str]:
    corpus_dir = DATA_DIR / "corpus" / "corpus"
    if not corpus_dir.exists():
        corpus_dir = DATA_DIR / "corpus"
    files = sorted((p for p in corpus_dir.rglob("*") if p.is_file()), key=lambda p: p.name)
    return {p.name: p.read_text(encoding="utf-8", errors="replace").strip() for p in files}


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ans = [r for r in rows if not r["is_impossible"]]
    unans = [r for r in rows if r["is_impossible"]]
    after_2000 = [r for r in ans if r["answer_only_after_2000"]]
    has_ref_ans = [r for r in ans if not r["missing_reference_answer"]]

    def _agg_ans(sub: list[dict[str, Any]]) -> dict[str, Any]:
        if not sub:
            return {"n": 0}
        n = len(sub)
        sub_with_ref = [r for r in sub if not r["missing_reference_answer"]]
        return {
            "n": n,
            "n_with_reference_answer": len(sub_with_ref),
            "recall_at_5": round(sum(r["recall_at_5"] for r in sub) / n, 4),
            "recall_at_10": round(sum(r["recall_at_10"] for r in sub) / n, 4),
            "mrr_at_10": round(sum(r["mrr_at_10"] for r in sub) / n, 4),
            "evidence_containment_n": sum(1 for r in sub_with_ref if r["context_contains_norm_answer"]),
            "evidence_containment_rate": round(
                sum(1 for r in sub_with_ref if r["context_contains_norm_answer"]) / max(1, len(sub_with_ref)), 4
            ),
            "false_refusal_n": sum(1 for r in sub if r["extractive_refused"]),
            "false_refusal_rate": round(sum(1 for r in sub if r["extractive_refused"]) / n, 4),
            "answered_citing_gold_doc_n": sum(1 for r in sub if (not r["extractive_refused"]) and r["extractive_cited_gold"]),
            "answered_citing_gold_doc_rate": round(
                sum(1 for r in sub if (not r["extractive_refused"]) and r["extractive_cited_gold"]) / n, 4
            ),
        }

    return {
        "total_n": len(rows),
        "answerable_n": len(ans),
        "unanswerable_n": len(unans),
        "answerable": _agg_ans(ans),
        "answer_only_after_2000": _agg_ans(after_2000),
        "unanswerable": {
            "n": len(unans),
            "correct_refusal_n": sum(1 for r in unans if r["extractive_refused"]),
            "correct_refusal_rate": round(sum(1 for r in unans if r["extractive_refused"]) / max(1, len(unans)), 4),
            "unanswerable_return_n": sum(1 for r in unans if not r["extractive_refused"]),
            "unanswerable_return_rate": round(sum(1 for r in unans if not r["extractive_refused"]) / max(1, len(unans)), 4),
        },
        "timing": {
            "query_embed_cache_hits": sum(1 for r in rows if r["query_embed_cache_hit"]),
            "query_embed_cache_misses": sum(1 for r in rows if not r["query_embed_cache_hit"]),
            "query_embed_ms_p50": pct([r["query_embed_ms"] for r in rows], 0.50),
            "query_embed_ms_p95": pct([r["query_embed_ms"] for r in rows], 0.95),
            "real_query_embed_ms_p50": pct([r["real_query_embed_ms"] for r in rows], 0.50),
            "real_query_embed_ms_p95": pct([r["real_query_embed_ms"] for r in rows], 0.95),
            "retrieval_ms_p50": pct([r["retrieval_ms"] for r in rows], 0.50),
            "retrieval_ms_p95": pct([r["retrieval_ms"] for r in rows], 0.95),
            "end_to_end_ms_p50": pct([r["end_to_end_ms"] for r in rows], 0.50),
            "end_to_end_ms_p95": pct([r["end_to_end_ms"] for r in rows], 0.95),
            "cold_end_to_end_ms_p50": pct([r["cold_end_to_end_ms"] for r in rows], 0.50),
            "cold_end_to_end_ms_p95": pct([r["cold_end_to_end_ms"] for r in rows], 0.95),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="TechQA Chunking & Evidence Benchmark")
    parser.add_argument("--strategy", required=True, choices=["truncated_2400", "fixed_window", "title_paragraph"])
    parser.add_argument("--split", required=True, choices=["dev_smoke", "dev", "eval", "all"])
    parser.add_argument("--arms", default="bm25_only,bge_only,hybrid_rrf")
    parser.add_argument("--window-chars", type=int, default=2000)
    parser.add_argument("--overlap-chars", type=int, default=300)
    parser.add_argument("--max-chunks", type=int, default=12)
    args = parser.parse_args()
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]

    records = json.loads((DATA_DIR / "train.json").read_text(encoding="utf-8"))
    split_data = json.loads(SPLIT_FILE.read_text(encoding="utf-8"))
    dev_ids = set(split_data["dev_ids"])
    eval_ids = set(split_data["eval_ids"])

    if args.split == "dev_smoke":
        active_records = [r for r in records if r["id"] in dev_ids][:20]
    elif args.split == "dev":
        active_records = [r for r in records if r["id"] in dev_ids]
    elif args.split == "eval":
        active_records = [r for r in records if r["id"] in eval_ids]
    else:
        active_records = records

    print(f"[evidence] strategy={args.strategy} split={args.split} queries={len(active_records)} arms={arms}", flush=True)
    doc_map = load_doc_map()
    chunks = build_chunks_for_corpus(
        doc_map,
        strategy=args.strategy,
        window_chars=args.window_chars,
        overlap_chars=args.overlap_chars,
        max_chunks=args.max_chunks,
    )
    chunk_ids = [c.chunk_id for c in chunks]
    chunk_texts = [c.text for c in chunks]
    chunk_lookup: dict[str, ChunkRecord] = {c.chunk_id: c for c in chunks}

    cfg = {
        "dataset": "techqa",
        "strategy": args.strategy,
        "window_chars": 2400 if args.strategy == "truncated_2400" else args.window_chars,
        "overlap_chars": 0 if args.strategy != "fixed_window" else args.overlap_chars,
        "max_chunks": 1 if args.strategy == "truncated_2400" else args.max_chunks,
        "max_length": 512,
    }
    corpus_sha = compute_corpus_sha256(chunk_ids, chunk_texts)

    # BM25 index over the EXACT SAME chunk texts
    bm25_path = CACHE_DIR / f"techqa_chunked_{args.strategy}_bm25.sqlite"
    bm25 = SQLiteFTS5BM25(bm25_path)
    t_b0 = perf_counter()
    bm25_cached = bm25.build(list(zip(chunk_ids, chunk_texts)), corpus_sha256=corpus_sha)
    bm25_build_s = round(perf_counter() - t_b0, 2)
    bm25_bytes = bm25_path.stat().st_size if bm25_path.exists() else 0
    print(f"[evidence] BM25 ready: chunks={len(chunks)} cached={bm25_cached} ({bm25_build_s}s, {bm25_bytes/1e6:.1f}MB)", flush=True)

    need_ml = any(a in ("bge_only", "hybrid_rrf") for a in arms)
    worker: OfflineMLWorker | None = None
    emb_mat: np.ndarray | None = None
    emb_meta: dict[str, Any] = {}
    if need_ml:
        worker = OfflineMLWorker()
        model_sha = worker.meta["models"]["bge"]["sha256"]
        cache_key = build_embedding_cache_key(
            corpus_sha256=corpus_sha, model_sha256=model_sha, preprocessing_config=cfg
        )
        npy_path = CACHE_DIR / f"techqa_chunked_{args.strategy}_bge.npy"
        meta_path = CACHE_DIR / f"techqa_chunked_{args.strategy}_bge.meta.json"
        if not (npy_path.exists() and meta_path.exists()):
            raise FileNotFoundError(f"Missing pre-cached BGE embeddings: {npy_path}. Run precache_chunked_bge.py first.")
        m = json.loads(meta_path.read_text(encoding="utf-8"))
        if m.get("cache_key") != cache_key or m.get("count") != len(chunks):
            raise ValueError(f"Cache key mismatch for {npy_path}: got {m.get('cache_key')} expected {cache_key}")
        emb_mat = np.load(npy_path)
        assert emb_mat.shape == (len(chunks), 384)
        emb_meta = {
            "cached": True,
            "cache_key": cache_key,
            "original_build_seconds": m.get("build_seconds"),
            "shape": list(emb_mat.shape),
            "disk_bytes": npy_path.stat().st_size,
        }
        print(f"[evidence] BGE verified cache loaded: {emb_meta['shape']} key={cache_key[:12]}", flush=True)

    all_results: dict[str, list[dict[str, Any]]] = {}
    try:
        q_embedder = QueryEmbedder(worker.embed_query) if worker is not None else None
        for arm in arms:
            print(f"[evidence] Running strategy={args.strategy} split={args.split} arm={arm}...", flush=True)
            rows: list[dict[str, Any]] = []
            for idx, rec in enumerate(active_records, start=1):
                qid = rec["id"]
                question = (rec.get("question") or "").strip()
                is_imp = bool(rec.get("is_impossible"))
                ref_answer = (rec.get("answer") or "").strip()
                gold_docs = {c["filename"] for c in (rec.get("contexts") or []) if c.get("filename")}

                # Post-hoc metadata ONLY (never passed to retriever or selector)
                after_2000 = False
                if (not is_imp) and ref_answer and gold_docs:
                    ans_n = normalize_text(ref_answer)
                    g_full = " ".join(doc_map.get(g, "") for g in gold_docs)
                    g_2000 = " ".join(doc_map.get(g, "")[:2000] for g in gold_docs)
                    after_2000 = (ans_n in normalize_text(g_full)) and (ans_n not in normalize_text(g_2000))

                cache_hit = False
                q_embed_ms = 0.0
                real_q_embed_ms = 0.0
                dense_chunk_scores: dict[str, float] = {}

                if arm == "bm25_only":
                    t_r0 = perf_counter()
                    c_ranked = bm25.search(question, top_k=CHUNK_CANDIDATE_K)
                    deduped = dedup_by_parent_doc(c_ranked, chunk_lookup, top_k_docs=TOP_K_DOCS)
                    retrieval_ms = (perf_counter() - t_r0) * 1000.0
                elif arm == "bge_only":
                    assert q_embedder is not None and emb_mat is not None
                    qe = q_embedder.encode(qid, question[:1500])
                    cache_hit, q_embed_ms, real_q_embed_ms = qe.cache_hit, qe.query_embed_ms, qe.real_query_embed_ms
                    t_r0 = perf_counter()
                    c_ranked = dense_search(qe.vector, emb_mat, chunk_ids, top_k=CHUNK_CANDIDATE_K)
                    dense_chunk_scores = dict(c_ranked)
                    deduped = dedup_by_parent_doc(c_ranked, chunk_lookup, top_k_docs=TOP_K_DOCS)
                    retrieval_ms = (perf_counter() - t_r0) * 1000.0
                elif arm == "hybrid_rrf":
                    assert q_embedder is not None and emb_mat is not None
                    qe = q_embedder.encode(qid, question[:1500])
                    cache_hit, q_embed_ms, real_q_embed_ms = qe.cache_hit, qe.query_embed_ms, qe.real_query_embed_ms
                    t_r0 = perf_counter()
                    b_res = bm25.search(question, top_k=CHUNK_CANDIDATE_K)
                    d_res = dense_search(qe.vector, emb_mat, chunk_ids, top_k=CHUNK_CANDIDATE_K)
                    dense_chunk_scores = dict(d_res)
                    fused = rrf_fuse([b_res, d_res], rrf_k=RRF_K, top_k=CHUNK_CANDIDATE_K)
                    deduped = dedup_by_parent_doc(fused, chunk_lookup, top_k_docs=TOP_K_DOCS)
                    retrieval_ms = (perf_counter() - t_r0) * 1000.0
                else:
                    raise ValueError(f"Unknown arm: {arm}")

                end_to_end_ms = q_embed_ms + retrieval_ms
                cold_end_to_end_ms = real_q_embed_ms + retrieval_ms

                top10_docs = [d["parent_doc_id"] for d in deduped[:TOP_K_DOCS]]
                r_metrics = compute_rank_metrics(top10_docs, gold_docs) if not is_imp else {}

                # Uniform final context budget: top 5 deduped parent docs' winning chunks, each <= 2,000 chars
                top5_entries = deduped[:EXTRACTOR_TOP_DOCS]
                actual_passages: list[str] = []
                passage_meta: list[dict[str, Any]] = []
                top5_for_ext: list[tuple[str, str, float]] = []
                for entry in top5_entries:
                    crec = chunk_lookup[entry["chunk_id"]]
                    p_txt = crec.text[:EXTRACTOR_MAX_PASSAGE_CHARS]
                    actual_passages.append(p_txt)
                    passage_meta.append({
                        "parent_doc_id": crec.parent_doc_id,
                        "chunk_id": crec.chunk_id,
                        "char_start": crec.char_start,
                        "char_end": crec.char_end,
                        "text_len": len(p_txt),
                    })
                    top5_for_ext.append((
                        crec.parent_doc_id,
                        p_txt,
                        float(dense_chunk_scores.get(crec.chunk_id, 0.0)),
                    ))

                ext = evaluate_extractive_answer(question, top5_for_ext, max_passage_chars=EXTRACTOR_MAX_PASSAGE_CHARS)
                contains_ans = (
                    context_contains_answer(actual_passages, ref_answer)
                    if ((not is_imp) and bool(ref_answer))
                    else False
                )

                rows.append({
                    "id": qid,
                    "strategy": args.strategy,
                    "split": "dev" if qid in dev_ids else "eval",
                    "arm": arm,
                    "is_impossible": is_imp,
                    "missing_reference_answer": (not is_imp) and (not ref_answer),
                    "answer_only_after_2000": after_2000,
                    "gold_doc_ids": sorted(gold_docs),
                    "top10_doc_ids": top10_docs,
                    "top5_context_offsets": passage_meta,
                    "context_contains_norm_answer": contains_ans,
                    "extractive_refused": ext["refused"],
                    "extractive_cited_doc_ids": ext["cited_doc_ids"],
                    "extractive_cited_gold": bool(set(ext["cited_doc_ids"]) & gold_docs),
                    "query_embed_cache_hit": cache_hit,
                    "query_embed_ms": round(q_embed_ms, 2),
                    "real_query_embed_ms": round(real_q_embed_ms, 2),
                    "retrieval_ms": round(retrieval_ms, 2),
                    "end_to_end_ms": round(end_to_end_ms, 2),
                    "cold_end_to_end_ms": round(cold_end_to_end_ms, 2),
                    **r_metrics,
                })
                if idx % 200 == 0 or idx == len(active_records):
                    print(f"[evidence] {args.strategy}/{args.split}/{arm}: {idx}/{len(active_records)}", flush=True)
            all_results[arm] = rows
    finally:
        bm25.close()
        if worker is not None:
            worker.close()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summaries = {arm: summarize_rows(rows) for arm, rows in all_results.items()}
    transitions: dict[str, Any] = {}
    if "bm25_only" in all_results:
        for other in ("bge_only", "hybrid_rrf"):
            if other in all_results:
                transitions[f"bm25_only_to_{other}_r10"] = compute_transitions(
                    all_results["bm25_only"], all_results[other], "recall_at_10", 1.0
                )

    out = {
        "generated_at": datetime.now(UTC).isoformat(),
        "strategy": args.strategy,
        "split": args.split,
        "corpus_docs": len(doc_map),
        "corpus_chunks": len(chunks),
        "config": {
            **cfg,
            "chunk_candidate_k": CHUNK_CANDIDATE_K,
            "rrf_k": RRF_K,
            "top_k_docs": TOP_K_DOCS,
            "extractor_top_docs": EXTRACTOR_TOP_DOCS,
            "extractor_max_passage_chars": EXTRACTOR_MAX_PASSAGE_CHARS,
            "max_total_context_chars": EXTRACTOR_TOP_DOCS * EXTRACTOR_MAX_PASSAGE_CHARS,
        },
        "index_cost": {
            "bm25_cached": bm25_cached,
            "bm25_build_seconds": bm25_build_s,
            "bm25_disk_bytes": bm25_bytes,
            "bge": emb_meta,
        },
        "summaries": summaries,
        "transitions": transitions,
    }
    (RESULTS_DIR / f"summary_{args.strategy}_{args.split}.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    for arm, rows in all_results.items():
        (RESULTS_DIR / f"cases_{args.strategy}_{args.split}_{arm}.json").write_text(
            json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    print(json.dumps(summaries, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
