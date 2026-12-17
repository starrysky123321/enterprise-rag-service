#!/usr/bin/env python3
"""Phase 04 TechQA Chunking & Multi-Model Retrieval/Selection Pipeline.

Stages:
  - stage1: Fixed bge_small across chunking schemes A, B, C, D, E (A verified vs old results; D reuses B without re-encoding).
  - stage2: Fixed dev-winning chunking scheme across bge_small, bge_base, bge_m3, qwen3_06b.
  - stage3_eval: Verify frozen dev winner & hashes, then one-shot replay all unique Stage 1 + Stage 2 arms on eval.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from datetime import datetime, timezone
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

from eval.public_rag.chunking import dedup_by_parent_doc, normalize_text
from eval.public_rag.common import (
    QueryEmbedder,
    SQLiteFTS5BM25,
    build_embedding_cache_key,
    compute_corpus_sha256,
    compute_rank_metrics,
    dense_search,
    rrf_fuse,
)
from eval.public_rag.phase04_chunking import (
    Phase04Chunk,
    allocate_bounded_parent_spans,
    bound_parent_span_around_child,
    build_phase04_chunks,
    compute_token_offsets,
    map_child_to_parent_1024,
)
from eval.public_rag.phase04_encoders import BGE_SMALL_SPEC, ModelSpec, SafeGPUEncoder
from eval.public_rag.selection import (
    CandidateDoc,
    SelectionConfig,
    select_context,
    selection_config_sha256,
    selection_module_sha256,
)

DATA_DIR = Path("/usr/agent/Antigravity-PublicRAG-data/techqa")
SPLIT_FILE = Path("/usr/agent/Antigravity-PublicRAG-results/techqa_frozen_split.json")
MODELS_MANIFEST = Path("/usr/agent/Antigravity-PublicRAG-data/phase04_models/models_manifest.json")
CACHE_DIR = Path("/usr/agent/Antigravity-PublicRAG-data/phase04_cache")
RESULTS_DIR = Path("/usr/agent/Antigravity-Phase04-results")

CHUNK_CANDIDATE_K = 100
RRF_K = 60
TOP_K_DOCS = 10
EXTRACTOR_TOP_DOCS = 5

STAGE1_STRATEGIES = (
    "A_char2000_ov300",
    "B_tok256_ov48",
    "C_tok384_ov64",
    "D_child256_parent1024",
    "E_tok256_ov48_title",
)


def pct(values: list[float | int], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, math.ceil(p * len(s)) - 1))
    return round(float(s[idx]), 2)


def load_doc_map() -> dict[str, str]:
    corpus_dir = DATA_DIR / "corpus" / "corpus"
    if not corpus_dir.exists():
        corpus_dir = DATA_DIR / "corpus"
    files = sorted((p for p in corpus_dir.rglob("*") if p.is_file()), key=lambda p: p.name)
    return {p.name: p.read_text(encoding="utf-8", errors="replace").strip() for p in files}


def build_model_specs() -> dict[str, ModelSpec]:
    specs = {"bge_small": BGE_SMALL_SPEC}
    if MODELS_MANIFEST.exists():
        mf = json.loads(MODELS_MANIFEST.read_text(encoding="utf-8"))
        if "bge-base-en-v1.5" in mf:
            e = mf["bge-base-en-v1.5"]
            specs["bge_base"] = ModelSpec(
                key="bge_base",
                hf_repo=e["repo"],
                revision=e["revision"],
                local_dir=e["local_dir"],
                pooling="cls",
                query_prefix="Represent this sentence for searching relevant passages: ",
                max_length=512,
                default_batch_size=96,
                dtype="float16",
                expected_safetensors_sha256=e["files"]["model.safetensors"]["sha256"],
            )
        if "bge-m3" in mf:
            e = mf["bge-m3"]
            specs["bge_m3"] = ModelSpec(
                key="bge_m3",
                hf_repo=e["repo"],
                revision=e["revision"],
                local_dir=e["local_dir"],
                pooling="cls",
                query_prefix="",
                max_length=1024,
                default_batch_size=48,
                dtype="float16",
                expected_safetensors_sha256=e["files"]["model.safetensors"]["sha256"],
            )
        if "Qwen3-Embedding-0.6B" in mf:
            e = mf["Qwen3-Embedding-0.6B"]
            specs["qwen3_06b"] = ModelSpec(
                key="qwen3_06b",
                hf_repo=e["repo"],
                revision=e["revision"],
                local_dir=e["local_dir"],
                pooling="last_token",
                query_prefix="Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:",
                max_length=1024,
                default_batch_size=32,
                dtype="float16",
                expected_safetensors_sha256=e["files"]["model.safetensors"]["sha256"],
            )
    return specs


def load_or_build_dense_cache(
    *,
    cache_name: str,
    chunks: list[Phase04Chunk],
    chunk_cfg: dict[str, Any],
    spec: ModelSpec,
    encoder: SafeGPUEncoder,
    shard_size: int = 4096,
) -> tuple[np.ndarray, dict[str, Any]]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    chunk_ids = [c.chunk_id for c in chunks]
    chunk_texts = [c.index_text for c in chunks]
    corpus_sha = compute_corpus_sha256(chunk_ids, chunk_texts)

    cache_key = build_embedding_cache_key(
        corpus_sha256=corpus_sha,
        model_sha256=encoder.safetensors_sha256,
        preprocessing_config={
            **chunk_cfg,
            "inference": spec.to_inference_config(),
        },
    )
    npy_path = CACHE_DIR / f"{cache_name}.npy"
    meta_path = CACHE_DIR / f"{cache_name}.meta.json"
    part_dir = CACHE_DIR / f"{cache_name}_parts"

    if npy_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("cache_key") == cache_key and meta.get("count") == len(chunks):
            mat = np.load(npy_path)
            if mat.shape == (len(chunks), encoder.dim):
                print(f"[cache] HIT {cache_name}: shape={list(mat.shape)} key={cache_key[:12]}", flush=True)
                return mat, {**meta, "cached": True, "disk_bytes": npy_path.stat().st_size}

    part_dir.mkdir(parents=True, exist_ok=True)
    t0 = perf_counter()
    parts: list[np.ndarray] = []
    total = len(chunks)
    trunc_total = 0
    final_bs = spec.default_batch_size

    for start in range(0, total, shard_size):
        end = min(total, start + shard_size)
        pfile = part_dir / f"part_{cache_key[:12]}_{start:06d}_{end:06d}.npy"
        pmeta = part_dir / f"part_{cache_key[:12]}_{start:06d}_{end:06d}.json"
        if pfile.exists() and pmeta.exists():
            arr = np.load(pfile)
            pm = json.loads(pmeta.read_text(encoding="utf-8"))
            if arr.shape == (end - start, encoder.dim):
                parts.append(arr)
                trunc_total += int(pm.get("truncated_count", 0))
                continue

        arr, st = encoder.encode_texts(chunk_texts[start:end])
        np.save(pfile, arr)
        pmeta.write_text(json.dumps(st) + "\n", encoding="utf-8")
        parts.append(arr)
        trunc_total += int(st["truncated_count"])
        final_bs = int(st["final_batch_size"])
        elapsed = perf_counter() - t0
        rate = end / max(1e-6, elapsed)
        print(
            f"[encode] {cache_name}: {end}/{total} ({100*end/total:.1f}%) "
            f"elapsed={elapsed:.1f}s rate={rate:.1f} chunks/s peak_vram={encoder.peak_vram_mb():.1f}MB",
            flush=True,
        )

    mat = np.vstack(parts).astype(np.float32)
    np.save(npy_path, mat)
    elapsed_total = round(perf_counter() - t0, 2)
    meta = {
        "cached": False,
        "cache_key": cache_key,
        "corpus_sha256": corpus_sha,
        "model_sha256": encoder.safetensors_sha256,
        "model_spec": spec.to_inference_config(),
        "chunk_config": chunk_cfg,
        "count": total,
        "dim": int(mat.shape[1]),
        "build_seconds": elapsed_total,
        "throughput_chunks_per_sec": round(total / max(1e-6, elapsed_total), 2),
        "peak_vram_mb": encoder.peak_vram_mb(),
        "truncated_count": trunc_total,
        "truncation_rate": round(trunc_total / max(1, total), 6),
        "final_batch_size": final_bs,
        "disk_bytes": npy_path.stat().st_size,
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return mat, meta


def summarize_arm_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ans = [r for r in rows if not r["is_impossible"]]
    refs = [r for r in ans if not r["missing_reference_answer"]]
    a2k = [r for r in refs if r["answer_only_after_2000"]]
    top5_refs = [r for r in refs if r["gold_in_top5"]]
    unans = [r for r in rows if r["is_impossible"]]

    def _agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
        if not sub:
            return {"n": 0}
        n = len(sub)
        return {
            "n": n,
            "recall_at_5": round(sum(r["recall_at_5"] for r in sub) / n, 4),
            "recall_at_10": round(sum(r["recall_at_10"] for r in sub) / n, 4),
            "mrr_at_10": round(sum(r["mrr_at_10"] for r in sub) / n, 4),
            "gold_single_span_n": sum(1 for r in sub if r["gold_single_span_contains"]),
            "gold_single_span_rate": round(sum(1 for r in sub if r["gold_single_span_contains"]) / n, 4),
            "any_single_span_n": sum(1 for r in sub if r["any_single_span_contains"]),
            "joined_context_n": sum(1 for r in sub if r["joined_context_contains"]),
            "raw_gold_single_span_n": sum(1 for r in sub if r["raw_gold_single_span_contains"]),
            "raw_gold_single_span_rate": round(sum(1 for r in sub if r["raw_gold_single_span_contains"]) / n, 4),
        }

    return {
        "total_n": len(rows),
        "answerable_n": len(ans),
        "refs_n": len(refs),
        "unanswerable_n": len(unans),
        "answerable_retrieval": {
            "n": len(ans),
            "recall_at_5": round(sum(r["recall_at_5"] for r in ans) / max(1, len(ans)), 4),
            "recall_at_10": round(sum(r["recall_at_10"] for r in ans) / max(1, len(ans)), 4),
            "mrr_at_10": round(sum(r["mrr_at_10"] for r in ans) / max(1, len(ans)), 4),
        },
        "refs": _agg(refs),
        "cond_gold_in_top5": _agg(top5_refs),
        "after_2000": _agg(a2k),
        "budget": {
            "sec_chars_mean": round(sum(r["actual_chars"] for r in rows) / max(1, len(rows)), 1),
            "sec_chars_p95": pct([r["actual_chars"] for r in rows], 0.95),
            "sec_chars_max": max((r["actual_chars"] for r in rows), default=0),
            "raw_chars_mean": round(sum(r["raw_actual_chars"] for r in rows) / max(1, len(rows)), 1),
            "raw_chars_max": max((r["raw_actual_chars"] for r in rows), default=0),
            "unans_chars_mean": round(sum(r["actual_chars"] for r in unans) / max(1, len(unans)), 1),
        },
        "timing": {
            "cache_hits": sum(1 for r in rows if r["query_embed_cache_hit"]),
            "cache_misses": sum(1 for r in rows if not r["query_embed_cache_hit"]),
            "query_truncated_n": sum(1 for r in rows if r["query_truncated"]),
            "query_embed_ms_p50": pct([r["query_embed_ms"] for r in rows], 0.50),
            "query_embed_ms_p95": pct([r["query_embed_ms"] for r in rows], 0.95),
            "real_query_embed_ms_p50": pct([r["real_query_embed_ms"] for r in rows], 0.50),
            "real_query_embed_ms_p95": pct([r["real_query_embed_ms"] for r in rows], 0.95),
            "retrieval_ms_p50": pct([r["retrieval_ms"] for r in rows], 0.50),
            "retrieval_ms_p95": pct([r["retrieval_ms"] for r in rows], 0.95),
            "selection_ms_p50": pct([r["selection_ms"] for r in rows], 0.50),
            "selection_ms_p95": pct([r["selection_ms"] for r in rows], 0.95),
            "cold_end_to_end_ms_p50": pct([r["cold_end_to_end_ms"] for r in rows], 0.50),
            "cold_end_to_end_ms_p95": pct([r["cold_end_to_end_ms"] for r in rows], 0.95),
        },
    }


def evaluate_chunk_scheme(
    *,
    arm_prefix: str,
    strategy: str,
    split: str,
    active_records: list[dict[str, Any]],
    doc_map: dict[str, str],
    chunks: list[Phase04Chunk],
    chunk_cfg: dict[str, Any],
    spec: ModelSpec,
    encoder: SafeGPUEncoder,
    small_tok: Any,
    sel_cfg: SelectionConfig,
    arms: tuple[str, ...] = ("bm25_only", "dense_only", "hybrid_rrf"),
    also_eval_parent_1024: bool = False,
    cache_prefix_override: str | None = None,
) -> dict[str, Any]:
    chunk_ids = [c.chunk_id for c in chunks]
    chunk_texts = [c.index_text for c in chunks]
    chunk_lookup: dict[str, Any] = {c.chunk_id: c for c in chunks}
    corpus_sha = compute_corpus_sha256(chunk_ids, chunk_texts)

    tag = cache_prefix_override or f"{strategy}_{len(chunks)}"
    bm25_path = CACHE_DIR / f"bm25_{tag}.sqlite"
    bm25 = SQLiteFTS5BM25(bm25_path)
    t_b0 = perf_counter()
    bm25_cached = bm25.build(list(zip(chunk_ids, chunk_texts)), corpus_sha256=corpus_sha)
    bm25_build_s = round(perf_counter() - t_b0, 2)
    bm25_bytes = bm25_path.stat().st_size if bm25_path.exists() else 0

    cache_name = f"emb_{tag}_{spec.key}"
    emb_mat, emb_meta = load_or_build_dense_cache(
        cache_name=cache_name,
        chunks=chunks,
        chunk_cfg=chunk_cfg,
        spec=spec,
        encoder=encoder,
    )

    q_trunc_map: dict[str, bool] = {}

    def _embed_q(txt: str) -> np.ndarray:
        vec, tr = encoder.encode_query(txt)
        q_trunc_map[txt] = tr
        return vec

    q_embedder = QueryEmbedder(_embed_q)
    doc_offsets_cache: dict[str, list[tuple[int, int]]] = {}

    def _get_doc_offsets(did: str) -> list[tuple[int, int]]:
        if did not in doc_offsets_cache:
            doc_offsets_cache[did] = compute_token_offsets(small_tok, doc_map[did])
        return doc_offsets_cache[did]

    out_results: dict[str, list[dict[str, Any]]] = {a: [] for a in arms}
    d_parent_results: dict[str, list[dict[str, Any]]] = {a: [] for a in arms} if also_eval_parent_1024 else {}

    try:
        for arm in arms:
            print(f"[eval] {arm_prefix} / {spec.key} / {split} / {arm} ({len(active_records)} queries)...", flush=True)
            for rec in active_records:
                qid = rec["id"]
                question = (rec.get("question") or "").strip()
                is_imp = bool(rec.get("is_impossible"))
                ref_ans = (rec.get("answer") or "").strip()
                missing_ref = (not is_imp) and (not ref_ans)
                ref_norm = "" if (is_imp or missing_ref) else normalize_text(ref_ans)
                gold_docs = {c["filename"] for c in (rec.get("contexts") or []) if c.get("filename")}

                after_2000 = False
                if (not is_imp) and ref_ans and gold_docs:
                    g_full = " ".join(doc_map.get(g, "") for g in gold_docs)
                    g_2000 = " ".join(doc_map.get(g, "")[:2000] for g in gold_docs)
                    after_2000 = (ref_norm in normalize_text(g_full)) and (ref_norm not in normalize_text(g_2000))

                cache_hit = False
                q_embed_ms = 0.0
                real_q_embed_ms = 0.0
                q_truncated = False

                if arm == "bm25_only":
                    t_r0 = perf_counter()
                    c_ranked = bm25.search(question, top_k=CHUNK_CANDIDATE_K)
                    deduped = dedup_by_parent_doc(c_ranked, chunk_lookup, top_k_docs=TOP_K_DOCS)
                    retrieval_ms = (perf_counter() - t_r0) * 1000.0
                elif arm == "dense_only":
                    qe = q_embedder.encode(qid, question)
                    cache_hit, q_embed_ms, real_q_embed_ms = qe.cache_hit, qe.query_embed_ms, qe.real_query_embed_ms
                    q_truncated = q_trunc_map.get(question, False)
                    t_r0 = perf_counter()
                    c_ranked = dense_search(qe.vector, emb_mat, chunk_ids, top_k=CHUNK_CANDIDATE_K)
                    deduped = dedup_by_parent_doc(c_ranked, chunk_lookup, top_k_docs=TOP_K_DOCS)
                    retrieval_ms = (perf_counter() - t_r0) * 1000.0
                elif arm == "hybrid_rrf":
                    qe = q_embedder.encode(qid, question)
                    cache_hit, q_embed_ms, real_q_embed_ms = qe.cache_hit, qe.query_embed_ms, qe.real_query_embed_ms
                    q_truncated = q_trunc_map.get(question, False)
                    t_r0 = perf_counter()
                    b_res = bm25.search(question, top_k=CHUNK_CANDIDATE_K)
                    d_res = dense_search(qe.vector, emb_mat, chunk_ids, top_k=CHUNK_CANDIDATE_K)
                    fused = rrf_fuse([b_res, d_res], rrf_k=RRF_K, top_k=CHUNK_CANDIDATE_K * 2)
                    deduped = dedup_by_parent_doc(fused, chunk_lookup, top_k_docs=TOP_K_DOCS)
                    retrieval_ms = (perf_counter() - t_r0) * 1000.0
                else:
                    raise ValueError(arm)

                top10_docs = [d["parent_doc_id"] for d in deduped[:TOP_K_DOCS]]
                r_metrics = compute_rank_metrics(top10_docs, gold_docs) if not is_imp else {}
                top5 = deduped[:EXTRACTOR_TOP_DOCS]
                top5_doc_ids = [d["parent_doc_id"] for d in top5]

                def _eval_with_candidates(cands: list[CandidateDoc], doc_ids: list[str], mode_tag: str) -> dict[str, Any]:
                    sec_res = select_context(question, cands, "section_query_select", sel_cfg)
                    if mode_tag == "D_child256_parent1024":
                        parent_inputs = []
                        for c_entry, cand in zip(top5, cands, strict=True):
                            crec = chunk_lookup[c_entry["chunk_id"]]
                            offs = _get_doc_offsets(crec.parent_doc_id)
                            ps, pe, _, _ = map_child_to_parent_1024(
                                cand.text, offs, crec.tok_start, crec.tok_end, parent_tokens=1024
                            )
                            parent_inputs.append((ps, pe, crec.char_start, crec.char_end))
                        b_spans = allocate_bounded_parent_spans(
                            parent_inputs, max_total_chars=sel_cfg.max_total_chars, sep_len=1, initial_per_doc_cap=2000
                        )
                        raw_passages = [cand.text[s:e] for cand, (s, e) in zip(cands, b_spans, strict=True)]
                        raw_rendered = "\n".join(raw_passages)
                        raw_offsets = [
                            {"rank": idx + 1, "parent_doc_id": did, "intervals": [[s, e]], "doc_chars": e - s}
                            for idx, (did, (s, e)) in enumerate(zip(doc_ids, b_spans, strict=True))
                        ]
                        raw_doc_spans = [[(s, e)] for (s, e) in b_spans]
                        raw_chars = len(raw_rendered)
                    else:
                        raw_res = select_context(question, cands, "baseline_single_chunk", sel_cfg)
                        raw_doc_spans = raw_res.doc_spans
                        raw_rendered = raw_res.rendered_context
                        raw_chars = raw_res.total_chars
                        raw_offsets = [
                            {"rank": idx + 1, "parent_doc_id": did, "intervals": [[s, e] for s, e in sp], "doc_chars": dc}
                            for idx, (did, sp, dc) in enumerate(zip(doc_ids, raw_res.doc_spans, raw_res.per_doc_chars, strict=True))
                        ]

                    def _check_spans(sp_list: list[list[tuple[int, int]]], rendered: str) -> tuple[bool, bool, bool]:
                        if not ref_norm:
                            return (False, False, False)
                        gs = False
                        as_ = False
                        for cand, did, ivs in zip(cands, doc_ids, sp_list, strict=True):
                            for s, e in ivs:
                                if ref_norm in normalize_text(cand.text[s:e]):
                                    as_ = True
                                    if did in gold_docs:
                                        gs = True
                        jc = ref_norm in normalize_text(rendered)
                        return (gs, as_, jc)

                    gs, as_, jc = _check_spans(sec_res.doc_spans, sec_res.rendered_context)
                    r_gs, r_as, _ = _check_spans(raw_doc_spans, raw_rendered)

                    sec_offsets = [
                        {"rank": idx + 1, "parent_doc_id": did, "intervals": [[s, e] for s, e in sp], "doc_chars": dc}
                        for idx, (did, sp, dc) in enumerate(zip(doc_ids, sec_res.doc_spans, sec_res.per_doc_chars, strict=True))
                    ]
                    cold_ms = real_q_embed_ms + retrieval_ms + sec_res.elapsed_ms
                    return {
                        "id": qid,
                        "scheme": mode_tag,
                        "model": spec.key,
                        "split": split,
                        "arm": arm,
                        "is_impossible": is_imp,
                        "missing_reference_answer": missing_ref,
                        "answer_only_after_2000": after_2000,
                        "gold_doc_ids": sorted(gold_docs),
                        "top10_doc_ids": top10_docs,
                        "top5_doc_ids": top5_doc_ids,
                        "gold_in_top5": bool(gold_docs & set(top5_doc_ids)),
                        "selected_offsets": sec_offsets,
                        "actual_chars": sec_res.total_chars,
                        "raw_offsets": raw_offsets,
                        "raw_actual_chars": raw_chars,
                        "gold_single_span_contains": gs,
                        "any_single_span_contains": as_,
                        "joined_context_contains": jc,
                        "raw_gold_single_span_contains": r_gs,
                        "raw_any_single_span_contains": r_as,
                        "query_embed_cache_hit": cache_hit,
                        "query_truncated": q_truncated,
                        "query_embed_ms": round(q_embed_ms, 3),
                        "real_query_embed_ms": round(real_q_embed_ms, 3),
                        "retrieval_ms": round(retrieval_ms, 3),
                        "selection_ms": round(sec_res.elapsed_ms, 3),
                        "cold_end_to_end_ms": round(cold_ms, 3),
                        **r_metrics,
                    }

                base_cands = [
                    CandidateDoc(
                        rank=idx + 1,
                        text=doc_map[d["parent_doc_id"]],
                        hit_start=int(d["char_start"]),
                        hit_end=int(d["char_end"]),
                    )
                    for idx, d in enumerate(top5)
                ]
                out_results[arm].append(_eval_with_candidates(base_cands, top5_doc_ids, strategy))

                if also_eval_parent_1024:
                    p_cands = []
                    for idx, d in enumerate(top5):
                        crec = chunk_lookup[d["chunk_id"]]
                        dtxt = doc_map[crec.parent_doc_id]
                        offs = _get_doc_offsets(crec.parent_doc_id)
                        ps, pe, _, _ = map_child_to_parent_1024(
                            dtxt, offs, crec.tok_start, crec.tok_end, parent_tokens=1024
                        )
                        bs, be = bound_parent_span_around_child(ps, pe, crec.char_start, crec.char_end, 2000)
                        p_cands.append(CandidateDoc(rank=idx + 1, text=dtxt, hit_start=bs, hit_end=be))
                    d_parent_results[arm].append(_eval_with_candidates(p_cands, top5_doc_ids, "D_child256_parent1024"))
    finally:
        bm25.close()

    res_bundle = {
        "scheme": strategy,
        "model": spec.key,
        "split": split,
        "index_cost": {
            "bm25_cached": bm25_cached,
            "bm25_build_seconds": bm25_build_s,
            "bm25_disk_bytes": bm25_bytes,
            "dense": emb_meta,
        },
        "arms": {a: summarize_arm_rows(rows) for a, rows in out_results.items()},
        "per_case": out_results,
    }
    if also_eval_parent_1024:
        res_bundle["d_parent_1024"] = {
            "scheme": "D_child256_parent1024",
            "model": spec.key,
            "split": split,
            "index_cost": {"reused_from": strategy, "extra_encode_seconds": 0.0, "extra_disk_bytes": 0},
            "arms": {a: summarize_arm_rows(rows) for a, rows in d_parent_results.items()},
            "per_case": d_parent_results,
        }
    return res_bundle


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 04 TechQA Evaluation")
    parser.add_argument("--stage", required=True, choices=["stage1", "stage2", "stage3_eval"])
    parser.add_argument("--split", required=True, choices=["dev_smoke", "dev", "eval"])
    parser.add_argument("--dev-winner", default="", help="Winning scheme from Stage 1 dev (for stage2/stage3)")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    records = json.loads((DATA_DIR / "train.json").read_text(encoding="utf-8"))
    split_data = json.loads(SPLIT_FILE.read_text(encoding="utf-8"))
    dev_ids = set(split_data["dev_ids"])
    eval_ids = set(split_data["eval_ids"])

    if args.split == "dev_smoke":
        active_records = [r for r in records if r["id"] in dev_ids][:20]
    elif args.split == "dev":
        active_records = [r for r in records if r["id"] in dev_ids]
    else:
        active_records = [r for r in records if r["id"] in eval_ids]

    doc_map = load_doc_map()
    if args.split == "dev_smoke":
        # Smoke subset: gold docs of dev_smoke + first 500 docs so smoke finishes in ~2s
        smoke_gold = {c["filename"] for r in active_records for c in (r.get("contexts") or []) if c.get("filename")}
        smoke_keys = sorted(smoke_gold | set(sorted(doc_map.keys())[:400]))
        active_doc_map = {k: doc_map[k] for k in smoke_keys}
        cache_tag_suffix = "_smoke400"
    else:
        active_doc_map = doc_map
        cache_tag_suffix = ""

    specs = build_model_specs()
    sel_cfg = SelectionConfig()

    if args.stage == "stage1":
        small_enc = SafeGPUEncoder(specs["bge_small"])
        try:
            stage_summary: dict[str, Any] = {
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "stage": "stage1",
                "split": args.split,
                "model": "bge_small",
                "selection_module_sha256": selection_module_sha256(),
                "selection_config_sha256": selection_config_sha256(sel_cfg),
                "schemes": {},
            }
            for strat in ("A_char2000_ov300", "B_tok256_ov48", "C_tok384_ov64", "E_tok256_ov48_title"):
                chunks, cmeta = build_phase04_chunks(active_doc_map, strat, small_tokenizer=small_enc.tokenizer)
                ccfg = {
                    "strategy": strat,
                    "title_budget_tokens": 64 if strat == "E_tok256_ov48_title" else 0,
                    "max_chunks": 12 if strat == "A_char2000_ov300" else None,
                }
                bundle = evaluate_chunk_scheme(
                    arm_prefix=f"stage1_{strat}",
                    strategy=strat,
                    split=args.split,
                    active_records=active_records,
                    doc_map=active_doc_map,
                    chunks=chunks,
                    chunk_cfg=ccfg,
                    spec=specs["bge_small"],
                    encoder=small_enc,
                    small_tok=small_enc.tokenizer,
                    sel_cfg=sel_cfg,
                    also_eval_parent_1024=(strat == "B_tok256_ov48"),
                    cache_prefix_override=f"{strat}_{len(chunks)}{cache_tag_suffix}",
                )
                stage_summary["schemes"][strat] = {
                    "chunk_stats": cmeta,
                    "index_cost": bundle["index_cost"],
                    "arms": bundle["arms"],
                }
                for a, rows in bundle["per_case"].items():
                    (RESULTS_DIR / f"cases_{args.split}_{strat}_bge_small_{a}.json").write_text(
                        json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
                    )
                if "d_parent_1024" in bundle:
                    db = bundle["d_parent_1024"]
                    stage_summary["schemes"]["D_child256_parent1024"] = {
                        "chunk_stats": {"reused_from": "B_tok256_ov48"},
                        "index_cost": db["index_cost"],
                        "arms": db["arms"],
                    }
                    for a, rows in db["per_case"].items():
                        (RESULTS_DIR / f"cases_{args.split}_D_child256_parent1024_bge_small_{a}.json").write_text(
                            json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
                        )
            (RESULTS_DIR / f"summary_stage1_{args.split}.json").write_text(
                json.dumps(stage_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            print("[stage1] DONE. Hybrid RRF summary:")
            for s, d in stage_summary["schemes"].items():
                hr = d["arms"]["hybrid_rrf"]
                rf = hr["refs"]
                ar = hr["answerable_retrieval"]
                print(
                    f"  {s:24s} | hybrid_gs={rf['gold_single_span_n']}/{rf['n']} ({100*rf['gold_single_span_rate']:.2f}%) "
                    f"| raw={rf['raw_gold_single_span_n']}/{rf['n']} "
                    f"| R@5={ar['recall_at_5']:.4f} MRR@10={ar['mrr_at_10']:.4f} "
                    f"| dense_gs={d['arms']['dense_only']['refs']['gold_single_span_n']}/{rf['n']}"
                )
        finally:
            small_enc.close()

    elif args.stage == "stage2":
        winner = args.dev_winner
        if not winner:
            raise ValueError("--dev-winner is required for stage2")
        base_strat = "B_tok256_ov48" if winner == "D_child256_parent1024" else winner
        small_tok = SafeGPUEncoder(specs["bge_small"], device="cpu").tokenizer
        chunks, cmeta = build_phase04_chunks(active_doc_map, base_strat, small_tokenizer=small_tok)
        ccfg = {
            "strategy": base_strat,
            "title_budget_tokens": 64 if base_strat == "E_tok256_ov48_title" else 0,
            "max_chunks": 12 if base_strat == "A_char2000_ov300" else None,
        }
        stage2_summary: dict[str, Any] = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "stage": "stage2",
            "split": args.split,
            "dev_winner_scheme": winner,
            "indexed_base_scheme": base_strat,
            "models": {},
        }
        for mkey in ("bge_base", "bge_m3", "qwen3_06b"):
            if mkey not in specs:
                print(f"[stage2] WARNING: missing model {mkey}, skipping", flush=True)
                continue
            enc = SafeGPUEncoder(specs[mkey])
            try:
                bundle = evaluate_chunk_scheme(
                    arm_prefix=f"stage2_{winner}_{mkey}",
                    strategy=base_strat,
                    split=args.split,
                    active_records=active_records,
                    doc_map=active_doc_map,
                    chunks=chunks,
                    chunk_cfg=ccfg,
                    spec=specs[mkey],
                    encoder=enc,
                    small_tok=small_tok,
                    sel_cfg=sel_cfg,
                    arms=("dense_only", "hybrid_rrf"),
                    also_eval_parent_1024=(winner == "D_child256_parent1024"),
                    cache_prefix_override=f"{base_strat}_{len(chunks)}{cache_tag_suffix}",
                )
                use_b = bundle["d_parent_1024"] if winner == "D_child256_parent1024" else bundle
                stage2_summary["models"][mkey] = {
                    "index_cost": bundle["index_cost"],
                    "arms": use_b["arms"],
                }
                for a, rows in use_b["per_case"].items():
                    (RESULTS_DIR / f"cases_{args.split}_{winner}_{mkey}_{a}.json").write_text(
                        json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
                    )
            finally:
                enc.close()
        (RESULTS_DIR / f"summary_stage2_{args.split}.json").write_text(
            json.dumps(stage2_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print("[stage2] DONE.")

    elif args.stage == "stage3_eval":
        frozen_path = RESULTS_DIR / "frozen_phase04_config.json"
        if not frozen_path.exists():
            raise FileNotFoundError(f"Missing frozen config: {frozen_path}")
        frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
        assert frozen["selection_module_sha256"] == selection_module_sha256()
        assert frozen["selection_config_sha256"] == selection_config_sha256(sel_cfg)
        winner = frozen["dev_winner_scheme"]
        base_strat = "B_tok256_ov48" if winner == "D_child256_parent1024" else winner

        eval_summary: dict[str, Any] = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "stage": "stage3_eval",
            "split": "eval",
            "dev_winner_scheme": winner,
            "frozen_hashes": {
                "selection_module_sha256": frozen["selection_module_sha256"],
                "selection_config_sha256": frozen["selection_config_sha256"],
            },
            "unique_runs": {},
        }

        small_enc2 = SafeGPUEncoder(specs["bge_small"])
        try:
            for strat in ("A_char2000_ov300", "B_tok256_ov48", "C_tok384_ov64", "E_tok256_ov48_title"):
                chunks, cmeta = build_phase04_chunks(doc_map, strat, small_tokenizer=small_enc2.tokenizer)
                ccfg = {
                    "strategy": strat,
                    "title_budget_tokens": 64 if strat == "E_tok256_ov48_title" else 0,
                    "max_chunks": 12 if strat == "A_char2000_ov300" else None,
                }
                bundle = evaluate_chunk_scheme(
                    arm_prefix=f"eval_{strat}",
                    strategy=strat,
                    split="eval",
                    active_records=active_records,
                    doc_map=doc_map,
                    chunks=chunks,
                    chunk_cfg=ccfg,
                    spec=specs["bge_small"],
                    encoder=small_enc2,
                    small_tok=small_enc2.tokenizer,
                    sel_cfg=sel_cfg,
                    also_eval_parent_1024=(strat == "B_tok256_ov48"),
                )
                eval_summary["unique_runs"][f"{strat}__bge_small"] = {
                    "chunk_stats": cmeta,
                    "index_cost": bundle["index_cost"],
                    "arms": bundle["arms"],
                }
                for a, rows in bundle["per_case"].items():
                    (RESULTS_DIR / f"cases_eval_{strat}_bge_small_{a}.json").write_text(
                        json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
                    )
                if "d_parent_1024" in bundle:
                    db = bundle["d_parent_1024"]
                    eval_summary["unique_runs"]["D_child256_parent1024__bge_small"] = {
                        "chunk_stats": {"reused_from": "B_tok256_ov48"},
                        "index_cost": db["index_cost"],
                        "arms": db["arms"],
                    }
                    for a, rows in db["per_case"].items():
                        (RESULTS_DIR / f"cases_eval_D_child256_parent1024_bge_small_{a}.json").write_text(
                            json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
                        )
        finally:
            small_enc2.close()

        small_tok = SafeGPUEncoder(specs["bge_small"], device="cpu").tokenizer
        win_chunks, _ = build_phase04_chunks(doc_map, base_strat, small_tokenizer=small_tok)
        win_ccfg = {
            "strategy": base_strat,
            "title_budget_tokens": 64 if base_strat == "E_tok256_ov48_title" else 0,
            "max_chunks": 12 if base_strat == "A_char2000_ov300" else None,
        }
        for mkey in ("bge_base", "bge_m3", "qwen3_06b"):
            if mkey not in specs:
                continue
            enc = SafeGPUEncoder(specs[mkey])
            try:
                bundle = evaluate_chunk_scheme(
                    arm_prefix=f"eval_{winner}_{mkey}",
                    strategy=base_strat,
                    split="eval",
                    active_records=active_records,
                    doc_map=doc_map,
                    chunks=win_chunks,
                    chunk_cfg=win_ccfg,
                    spec=specs[mkey],
                    encoder=enc,
                    small_tok=small_tok,
                    sel_cfg=sel_cfg,
                    arms=("dense_only", "hybrid_rrf"),
                    also_eval_parent_1024=(winner == "D_child256_parent1024"),
                )
                use_b = bundle["d_parent_1024"] if winner == "D_child256_parent1024" else bundle
                eval_summary["unique_runs"][f"{winner}__{mkey}"] = {
                    "index_cost": bundle["index_cost"],
                    "arms": use_b["arms"],
                }
                for a, rows in use_b["per_case"].items():
                    (RESULTS_DIR / f"cases_eval_{winner}_{mkey}_{a}.json").write_text(
                        json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
                    )
            finally:
                enc.close()

        (RESULTS_DIR / "summary_stage3_eval.json").write_text(
            json.dumps(eval_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print("[stage3_eval] DONE.")


if __name__ == "__main__":
    main()
