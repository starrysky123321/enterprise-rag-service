#!/usr/bin/env python3
"""MetaRAG Cross-Issue OSSQA (dev 100 only, test sealed) 4-arm benchmark.

Strictly feeds ONLY query + query_context, excludes known_context_document_ids,
and never leaks target_issue_id, target_issue_url, answer_document_id, or silver_evidence_path.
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

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.public_rag.common import (
    OfflineMLWorker,
    QueryEmbedder,
    SQLiteFTS5BM25,
    compute_corpus_sha256,
    compute_rank_metrics,
    compute_transitions,
    dense_search,
    lexical_overlap,
    load_or_build_embeddings,
    overlap_bucket,
    pct,
    rrf_fuse,
)

DATA_DIR = Path("/usr/agent/Antigravity-PublicRAG-data/metarag")
CACHE_DIR = Path("/usr/agent/Antigravity-PublicRAG-data/embeddings_cache")
RESULTS_DIR = Path("/usr/agent/Antigravity-PublicRAG-results/metarag")

CANDIDATE_K = 50
RERANK_CANDIDATE_K = 20
RRF_K = 60


def build_query_input(item: dict[str, Any]) -> str:
    """Strictly use ONLY query and allowed query_context (no target/silver/reference fields)."""
    q = (item.get("query") or "").strip()
    ctx = (item.get("query_context") or "").strip()
    if ctx:
        return f"{q}\n{ctx[:1500]}"
    return q


def summarize_arm(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_bucket[r["overlap_bucket"]].append(r)

    bucket_summary = {}
    for b in ("low (<0.20)", "mid (0.20-0.45)", "high (>=0.45)"):
        sub = by_bucket.get(b, [])
        if sub:
            bucket_summary[b] = {
                "n": len(sub),
                "target_recall_at_5": round(sum(r["recall_at_5"] for r in sub) / len(sub), 4),
                "target_recall_at_10": round(sum(r["recall_at_10"] for r in sub) / len(sub), 4),
                "target_mrr_at_10": round(sum(r["mrr_at_10"] for r in sub) / len(sub), 4),
                "silver_path_recall_at_10": round(sum(r["silver_recall_at_10"] for r in sub) / len(sub), 4),
            }

    return {
        "n": n,
        "target_recall_at_5": round(sum(r["recall_at_5"] for r in rows) / n, 4),
        "target_recall_at_10": round(sum(r["recall_at_10"] for r in rows) / n, 4),
        "target_mrr_at_10": round(sum(r["mrr_at_10"] for r in rows) / n, 4),
        "silver_path_recall_at_5": round(sum(r["silver_recall_at_5"] for r in rows) / n, 4),
        "silver_path_recall_at_10": round(sum(r["silver_recall_at_10"] for r in rows) / n, 4),
        "silver_path_full_hit_at_10": sum(1 for r in rows if r["silver_recall_at_10"] == 1.0),
        "known_context_leaked_cases": sum(1 for r in rows if r["known_context_leaked"]),
        "p50_ms": pct([r["elapsed_ms"] for r in rows], 0.50),
        "p95_ms": pct([r["elapsed_ms"] for r in rows], 0.95),
        "by_lexical_overlap": bucket_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="MetaRAG dev 100 4-arm evaluation")
    parser.add_argument("--smoke", type=int, default=0, help="Run only first N dev queries as smoke test")
    parser.add_argument("--arms", default="bm25_only,bge_only,hybrid_rrf,hybrid_rerank")
    args = parser.parse_args()
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]

    dev = [
        json.loads(l)
        for l in (DATA_DIR / "data/queries/dev.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    if args.smoke > 0:
        dev = dev[: args.smoke]

    doc_ids: list[str] = []
    doc_texts: list[str] = []
    doc_map: dict[str, str] = {}
    with (DATA_DIR / "data/corpus/corpus.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            did = d["document_id"]
            txt = (d.get("text") or "").strip()
            doc_ids.append(did)
            doc_texts.append(txt[:2000])
            doc_map[did] = txt

    corpus_sha = compute_corpus_sha256(doc_ids, doc_texts)
    bm25 = SQLiteFTS5BM25(CACHE_DIR / "metarag_bm25.sqlite")
    t_bm25 = perf_counter()
    bm25.build(list(zip(doc_ids, doc_texts)), corpus_sha256=corpus_sha)
    bm25_build_s = round(perf_counter() - t_bm25, 2)

    need_ml = any(a in ("bge_only", "hybrid_rrf", "hybrid_rerank") for a in arms)
    worker: OfflineMLWorker | None = None
    emb_mat = None
    emb_meta: dict[str, Any] = {}
    if need_ml:
        worker = OfflineMLWorker()
        emb_mat, emb_meta = load_or_build_embeddings(
            CACHE_DIR / "metarag_bge_small_en_v15",
            doc_ids,
            doc_texts,
            worker,
            chunk_size=512,
            preprocessing_config={"dataset": "metarag", "strategy": "doc_trunc_2000", "max_length": 512},
        )

    all_results: dict[str, list[dict[str, Any]]] = {}
    try:
        # Pre-compute per-query lexical overlap with answer_document
        q_inputs = {item["query_id"]: build_query_input(item) for item in dev}
        q_overlaps = {
            item["query_id"]: round(lexical_overlap(q_inputs[item["query_id"]], doc_map.get(item["answer_document_id"], "")), 4)
            for item in dev
        }
        q_embedder = QueryEmbedder(worker.embed_query) if worker is not None else None

        for arm in arms:
            print(f"[metarag] Running arm={arm} on {len(dev)} dev queries...", flush=True)
            rows: list[dict[str, Any]] = []
            for item in dev:
                qid = item["query_id"]
                qtext = q_inputs[qid]
                exclude = set(item.get("known_context_document_ids") or [])
                target_id = item["answer_document_id"]
                silver_ids = set(item.get("silver_evidence_path") or [])

                cache_hit = False
                q_embed_ms = 0.0
                real_q_embed_ms = 0.0

                if arm == "bm25_only":
                    t_ret0 = perf_counter()
                    ranked = bm25.search(qtext, top_k=10, exclude_ids=exclude)
                    retrieval_ms = (perf_counter() - t_ret0) * 1000.0
                elif arm == "bge_only":
                    assert q_embedder is not None and emb_mat is not None
                    qe = q_embedder.encode(qid, qtext)
                    cache_hit, q_embed_ms, real_q_embed_ms = qe.cache_hit, qe.query_embed_ms, qe.real_query_embed_ms
                    t_ret0 = perf_counter()
                    ranked = dense_search(qe.vector, emb_mat, doc_ids, top_k=10, exclude_ids=exclude)
                    retrieval_ms = (perf_counter() - t_ret0) * 1000.0
                elif arm == "hybrid_rrf":
                    assert q_embedder is not None and emb_mat is not None
                    qe = q_embedder.encode(qid, qtext)
                    cache_hit, q_embed_ms, real_q_embed_ms = qe.cache_hit, qe.query_embed_ms, qe.real_query_embed_ms
                    t_ret0 = perf_counter()
                    b_res = bm25.search(qtext, top_k=CANDIDATE_K, exclude_ids=exclude)
                    d_res = dense_search(qe.vector, emb_mat, doc_ids, top_k=CANDIDATE_K, exclude_ids=exclude)
                    ranked = rrf_fuse([b_res, d_res], rrf_k=RRF_K, top_k=10)
                    retrieval_ms = (perf_counter() - t_ret0) * 1000.0
                elif arm == "hybrid_rerank":
                    assert q_embedder is not None and worker is not None and emb_mat is not None
                    qe = q_embedder.encode(qid, qtext)
                    cache_hit, q_embed_ms, real_q_embed_ms = qe.cache_hit, qe.query_embed_ms, qe.real_query_embed_ms
                    t_ret0 = perf_counter()
                    b_res = bm25.search(qtext, top_k=CANDIDATE_K, exclude_ids=exclude)
                    d_res = dense_search(qe.vector, emb_mat, doc_ids, top_k=CANDIDATE_K, exclude_ids=exclude)
                    cands = rrf_fuse([b_res, d_res], rrf_k=RRF_K, top_k=RERANK_CANDIDATE_K)
                    if cands:
                        cand_ids = [d for d, _ in cands]
                        cand_texts = [doc_map[d][:1500] for d in cand_ids]
                        scores = worker.rerank(qtext[:1000], cand_texts)
                        ranked = sorted(zip(cand_ids, scores), key=lambda x: (-x[1], x[0]))[:10]
                    else:
                        ranked = []
                    retrieval_ms = (perf_counter() - t_ret0) * 1000.0
                else:
                    raise ValueError(f"Unknown arm: {arm}")

                end_to_end_ms = q_embed_ms + retrieval_ms
                cold_end_to_end_ms = real_q_embed_ms + retrieval_ms

                top10_ids = [d for d, _ in ranked[:10]]
                t_metrics = compute_rank_metrics(top10_ids, {target_id})
                s_metrics = compute_rank_metrics(top10_ids, silver_ids)
                ov = q_overlaps[qid]
                rows.append({
                    "id": qid,
                    "arm": arm,
                    "target_id": target_id,
                    "silver_path_len": len(silver_ids),
                    "top10_ids": top10_ids,
                    "query_embed_cache_hit": cache_hit,
                    "query_embed_ms": round(q_embed_ms, 2),
                    "real_query_embed_ms": round(real_q_embed_ms, 2),
                    "retrieval_ms": round(retrieval_ms, 2),
                    "end_to_end_ms": round(end_to_end_ms, 2),
                    "elapsed_ms": round(cold_end_to_end_ms, 2),
                    "lexical_overlap": ov,
                    "overlap_bucket": overlap_bucket(ov),
                    "known_context_leaked": bool(set(top10_ids) & exclude),
                    **t_metrics,
                    "silver_recall_at_5": s_metrics.get("recall_at_5", 0.0),
                    "silver_recall_at_10": s_metrics.get("recall_at_10", 0.0),
                    "silver_mrr_at_10": s_metrics.get("mrr_at_10", 0.0),
                })
            all_results[arm] = rows
    finally:
        bm25.close()
        if worker is not None:
            worker.close()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    tag = f"smoke_{args.smoke}" if args.smoke > 0 else "dev_100"
    summaries = {arm: summarize_arm(rows) for arm, rows in all_results.items()}
    transitions: dict[str, Any] = {}
    if "bm25_only" in all_results:
        for other in ("bge_only", "hybrid_rrf", "hybrid_rerank"):
            if other in all_results:
                transitions[f"bm25_only_to_{other}_at10"] = compute_transitions(
                    all_results["bm25_only"], all_results[other], "recall_at_10", 1.0
                )
    if "hybrid_rrf" in all_results and "hybrid_rerank" in all_results:
        transitions["hybrid_rrf_to_hybrid_rerank_at10"] = compute_transitions(
            all_results["hybrid_rrf"], all_results["hybrid_rerank"], "recall_at_10", 1.0
        )

    out = {
        "generated_at": datetime.now(UTC).isoformat(),
        "dataset": "MapleBi/MetaRAG_Cross-Issue_OSSQA (dev only, test sealed)",
        "tag": tag,
        "corpus_size": len(doc_ids),
        "query_count": len(dev),
        "config": {"candidate_k": CANDIDATE_K, "rerank_candidate_k": RERANK_CANDIDATE_K, "rrf_k": RRF_K},
        "index_build": {"bm25_seconds": bm25_build_s, "bge_embeddings": emb_meta},
        "summaries": summaries,
        "transitions": transitions,
    }
    (RESULTS_DIR / f"metarag_{tag}_summary.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    for arm, rows in all_results.items():
        (RESULTS_DIR / f"metarag_{tag}_{arm}.json").write_text(
            json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    print(json.dumps(summaries, ensure_ascii=False, indent=2))
    print("TRANSITIONS:", json.dumps(
        {k: {mk: mv for mk, mv in v.items() if not mk.endswith("_sample")} for k, v in transitions.items()},
        indent=2,
    ))


if __name__ == "__main__":
    main()
