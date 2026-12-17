#!/usr/bin/env python3
"""TechQA-RAG-Eval (910 queries = 610 answerable + 300 unanswerable, 28,481 corpus docs) 4-arm benchmark.

Uses ONLY the shared full corpus index; never passes per-question contexts, answer, or filename to retrievers.
Strictly separates retrieval metrics (n=610 answerable + frozen dev/eval split) from extractive refusal/answer metrics
(n=610 answerable false refusal vs n=300 unanswerable false answer).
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
    evaluate_extractive_answer,
    lexical_overlap,
    load_or_build_embeddings,
    overlap_bucket,
    pct,
    rrf_fuse,
)

DATA_DIR = Path("/usr/agent/Antigravity-PublicRAG-data/techqa")
CACHE_DIR = Path("/usr/agent/Antigravity-PublicRAG-data/embeddings_cache")
RESULTS_DIR = Path("/usr/agent/Antigravity-PublicRAG-results/techqa")
SPLIT_FILE = Path("/usr/agent/Antigravity-PublicRAG-results/techqa_frozen_split.json")

CANDIDATE_K = 50
RERANK_CANDIDATE_K = 20
RRF_K = 60


def load_techqa_corpus() -> tuple[list[str], list[str], dict[str, str]]:
    corpus_dir = DATA_DIR / "corpus" / "corpus"
    if not corpus_dir.exists():
        corpus_dir = DATA_DIR / "corpus"
    files = sorted((p for p in corpus_dir.rglob("*") if p.is_file()), key=lambda p: p.name)
    doc_ids: list[str] = []
    doc_texts_embed: list[str] = []
    doc_map: dict[str, str] = {}
    for p in files:
        did = p.name
        txt = p.read_text(encoding="utf-8", errors="replace").strip()
        doc_ids.append(did)
        # BGE max_length=512 tokens (~2000-2400 chars); BM25 indexes full text from doc_map
        doc_texts_embed.append(txt[:2400])
        doc_map[did] = txt
    return doc_ids, doc_texts_embed, doc_map


def summarize_subset(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ans = [r for r in rows if not r["is_impossible"]]
    unans = [r for r in rows if r["is_impossible"]]

    by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in ans:
        by_bucket[r["overlap_bucket"]].append(r)
    bucket_summary = {}
    for b in ("low (<0.20)", "mid (0.20-0.45)", "high (>=0.45)"):
        sub = by_bucket.get(b, [])
        if sub:
            bucket_summary[b] = {
                "n": len(sub),
                "recall_at_5": round(sum(r["recall_at_5"] for r in sub) / len(sub), 4),
                "recall_at_10": round(sum(r["recall_at_10"] for r in sub) / len(sub), 4),
                "mrr_at_10": round(sum(r["mrr_at_10"] for r in sub) / len(sub), 4),
            }

    retrieval = {
        "answerable_n": len(ans),
        "recall_at_5": round(sum(r["recall_at_5"] for r in ans) / len(ans), 4) if ans else None,
        "recall_at_10": round(sum(r["recall_at_10"] for r in ans) / len(ans), 4) if ans else None,
        "mrr_at_10": round(sum(r["mrr_at_10"] for r in ans) / len(ans), 4) if ans else None,
        "p50_ms": pct([r["elapsed_ms"] for r in rows], 0.50),
        "p95_ms": pct([r["elapsed_ms"] for r in rows], 0.95),
        "by_lexical_overlap": bucket_summary,
    }

    ans_refused = sum(1 for r in ans if r["extractive_refused"])
    ans_cited_gold = sum(1 for r in ans if not r["extractive_refused"] and r["extractive_cited_gold"])
    unans_refused = sum(1 for r in unans if r["extractive_refused"])
    unans_false_ans = sum(1 for r in unans if not r["extractive_refused"])

    extractive_answer = {
        "answerable_n": len(ans),
        "false_refusal_n": ans_refused,
        "false_refusal_rate": round(ans_refused / len(ans), 4) if ans else None,
        "answered_citing_gold_doc_n": ans_cited_gold,
        "answered_citing_gold_doc_rate": round(ans_cited_gold / len(ans), 4) if ans else None,
        "unanswerable_n": len(unans),
        "correct_refusal_n": unans_refused,
        "correct_refusal_rate": round(unans_refused / len(unans), 4) if unans else None,
        "unanswerable_false_answer_n": unans_false_ans,
        "unanswerable_false_answer_rate": round(unans_false_ans / len(unans), 4) if unans else None,
    }

    return {
        "total_n": len(rows),
        "retrieval": retrieval,
        "extractive_answer": extractive_answer,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="TechQA-RAG-Eval 4-arm benchmark")
    parser.add_argument("--smoke", type=int, default=0, help="Run only first N queries as smoke test")
    parser.add_argument("--arms", default="bm25_only,bge_only,hybrid_rrf,hybrid_rerank")
    args = parser.parse_args()
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]

    records = json.loads((DATA_DIR / "train.json").read_text(encoding="utf-8"))
    if args.smoke > 0:
        records = records[: args.smoke]

    split_data = json.loads(SPLIT_FILE.read_text(encoding="utf-8")) if SPLIT_FILE.exists() else {}
    dev_ids = set(split_data.get("dev_ids", []))
    eval_ids = set(split_data.get("eval_ids", []))

    print("[techqa] Loading 28,481 corpus files...", flush=True)
    doc_ids, doc_texts_embed, doc_map = load_techqa_corpus()

    bm25_corpus_sha = compute_corpus_sha256(doc_ids, [doc_map[d] for d in doc_ids])
    bm25 = SQLiteFTS5BM25(CACHE_DIR / "techqa_bm25.sqlite")
    t_bm25 = perf_counter()
    bm25.build([(d, doc_map[d]) for d in doc_ids], corpus_sha256=bm25_corpus_sha)
    bm25_build_s = round(perf_counter() - t_bm25, 2)
    print(f"[techqa] BM25 index ready ({bm25_build_s}s)", flush=True)

    need_ml = any(a in ("bge_only", "hybrid_rrf", "hybrid_rerank") for a in arms)
    worker: OfflineMLWorker | None = None
    emb_mat = None
    emb_meta: dict[str, Any] = {}
    if need_ml:
        worker = OfflineMLWorker()
        emb_mat, emb_meta = load_or_build_embeddings(
            CACHE_DIR / "techqa_bge_small_en_v15",
            doc_ids,
            doc_texts_embed,
            worker,
            chunk_size=1024,
            preprocessing_config={"dataset": "techqa", "strategy": "truncated_2400", "max_length": 512},
        )
        print(f"[techqa] BGE embeddings ready: {emb_meta}", flush=True)

    all_results: dict[str, list[dict[str, Any]]] = {}
    try:
        q_embedder = QueryEmbedder(worker.embed_query) if worker is not None else None
        for arm in arms:
            print(f"[techqa] Running arm={arm} on {len(records)} queries...", flush=True)
            rows: list[dict[str, Any]] = []
            for idx, rec in enumerate(records, start=1):
                qid = rec["id"]
                question = (rec.get("question") or "").strip()
                is_imp = bool(rec.get("is_impossible"))
                gold_docs = {c["filename"] for c in (rec.get("contexts") or []) if c.get("filename")}
                ov = 0.0
                if gold_docs:
                    gold_text = " ".join(doc_map.get(g, "") for g in gold_docs)
                    ov = round(lexical_overlap(question, gold_text), 4)

                cache_hit = False
                q_embed_ms = 0.0
                real_q_embed_ms = 0.0
                dense_score_map: dict[str, float] = {}
                if arm == "bm25_only":
                    t_ret0 = perf_counter()
                    ranked = bm25.search(question, top_k=10)
                    retrieval_ms = (perf_counter() - t_ret0) * 1000.0
                elif arm == "bge_only":
                    assert q_embedder is not None and emb_mat is not None
                    qe = q_embedder.encode(qid, question[:1500])
                    cache_hit, q_embed_ms, real_q_embed_ms = qe.cache_hit, qe.query_embed_ms, qe.real_query_embed_ms
                    t_ret0 = perf_counter()
                    ranked = dense_search(qe.vector, emb_mat, doc_ids, top_k=10)
                    retrieval_ms = (perf_counter() - t_ret0) * 1000.0
                    dense_score_map = dict(ranked)
                elif arm == "hybrid_rrf":
                    assert q_embedder is not None and emb_mat is not None
                    qe = q_embedder.encode(qid, question[:1500])
                    cache_hit, q_embed_ms, real_q_embed_ms = qe.cache_hit, qe.query_embed_ms, qe.real_query_embed_ms
                    t_ret0 = perf_counter()
                    b_res = bm25.search(question, top_k=CANDIDATE_K)
                    d_res = dense_search(qe.vector, emb_mat, doc_ids, top_k=CANDIDATE_K)
                    dense_score_map = dict(d_res)
                    ranked = rrf_fuse([b_res, d_res], rrf_k=RRF_K, top_k=10)
                    retrieval_ms = (perf_counter() - t_ret0) * 1000.0
                elif arm == "hybrid_rerank":
                    assert q_embedder is not None and worker is not None and emb_mat is not None
                    qe = q_embedder.encode(qid, question[:1500])
                    cache_hit, q_embed_ms, real_q_embed_ms = qe.cache_hit, qe.query_embed_ms, qe.real_query_embed_ms
                    t_ret0 = perf_counter()
                    b_res = bm25.search(question, top_k=CANDIDATE_K)
                    d_res = dense_search(qe.vector, emb_mat, doc_ids, top_k=CANDIDATE_K)
                    dense_score_map = dict(d_res)
                    cands = rrf_fuse([b_res, d_res], rrf_k=RRF_K, top_k=RERANK_CANDIDATE_K)
                    if cands:
                        cand_ids = [d for d, _ in cands]
                        cand_texts = [doc_map[d][:1500] for d in cand_ids]
                        scores = worker.rerank(question[:1000], cand_texts)
                        ranked = sorted(zip(cand_ids, scores), key=lambda x: (-x[1], x[0]))[:10]
                    else:
                        ranked = []
                    retrieval_ms = (perf_counter() - t_ret0) * 1000.0
                else:
                    raise ValueError(f"Unknown arm: {arm}")

                end_to_end_ms = q_embed_ms + retrieval_ms
                cold_end_to_end_ms = real_q_embed_ms + retrieval_ms

                top10_ids = [d for d, _ in ranked[:10]]
                r_metrics = compute_rank_metrics(top10_ids, gold_docs) if not is_imp else {}

                # Extractive answerer evaluation on top-5 retrieved docs (separate from retrieval metrics)
                top5_for_ext = [
                    (d, doc_map.get(d, ""), float(dense_score_map.get(d, 0.0)))
                    for d in top10_ids[:5]
                ]
                ext = evaluate_extractive_answer(question, top5_for_ext)

                rows.append({
                    "id": qid,
                    "arm": arm,
                    "is_impossible": is_imp,
                    "missing_reference_answer": (not is_imp) and (not (rec.get("answer") or "").strip()),
                    "frozen_split": "dev" if qid in dev_ids else ("eval" if qid in eval_ids else "unknown"),
                    "gold_doc_ids": sorted(gold_docs),
                    "top10_ids": top10_ids,
                    "query_embed_cache_hit": cache_hit,
                    "query_embed_ms": round(q_embed_ms, 2),
                    "real_query_embed_ms": round(real_q_embed_ms, 2),
                    "retrieval_ms": round(retrieval_ms, 2),
                    "end_to_end_ms": round(end_to_end_ms, 2),
                    "elapsed_ms": round(cold_end_to_end_ms, 2),
                    "lexical_overlap": ov,
                    "overlap_bucket": overlap_bucket(ov) if not is_imp else None,
                    "extractive_refused": ext["refused"],
                    "extractive_cited_doc_ids": ext["cited_doc_ids"],
                    "extractive_cited_gold": bool(set(ext["cited_doc_ids"]) & gold_docs),
                    **r_metrics,
                })
                if idx % 200 == 0 or idx == len(records):
                    print(f"[techqa] arm={arm}: {idx}/{len(records)}", flush=True)
            all_results[arm] = rows
    finally:
        bm25.close()
        if worker is not None:
            worker.close()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    tag = f"smoke_{args.smoke}" if args.smoke > 0 else "full_910"
    summaries: dict[str, Any] = {}
    for arm, rows in all_results.items():
        summaries[arm] = {
            "all_910": summarize_subset(rows),
            "frozen_eval_728": summarize_subset([r for r in rows if r["frozen_split"] == "eval"]),
            "frozen_dev_182": summarize_subset([r for r in rows if r["frozen_split"] == "dev"]),
        }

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
        "dataset": "nvidia/TechQA-RAG-Eval (train.json 910 + full 28,481 corpus)",
        "tag": tag,
        "corpus_size": len(doc_ids),
        "query_count": len(records),
        "config": {"candidate_k": CANDIDATE_K, "rerank_candidate_k": RERANK_CANDIDATE_K, "rrf_k": RRF_K},
        "index_build": {"bm25_seconds": bm25_build_s, "bge_embeddings": emb_meta},
        "summaries": summaries,
        "transitions": transitions,
    }
    (RESULTS_DIR / f"techqa_{tag}_summary.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    for arm, rows in all_results.items():
        (RESULTS_DIR / f"techqa_{tag}_{arm}.json").write_text(
            json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    print(json.dumps({a: s["all_910"] for a, s in summaries.items()}, ensure_ascii=False, indent=2))
    print("TRANSITIONS:", json.dumps(
        {k: {mk: mv for mk, mv in v.items() if not mk.endswith("_sample")} for k, v in transitions.items()},
        indent=2,
    ))


if __name__ == "__main__":
    main()
