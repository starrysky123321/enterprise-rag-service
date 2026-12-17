#!/usr/bin/env python3
"""Antigravity-Fusion Runner: runs all 5 comparisons (A, B/C, D, E) on dev, freezes winners, and replays eval once."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
sys.modules["scipy"] = None

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.public_rag.chunking import normalize_text
from eval.public_rag.fusion_algorithms import (
    adaptive_rrf_params,
    allocate_rank_weighted_parent_spans,
    chunk_level_weighted_rrf,
    doc_level_weighted_rrf,
    extract_observable_features,
)
from eval.public_rag.phase04_chunking import (
    allocate_bounded_parent_spans,
    bound_parent_span_around_child,
    compute_token_offsets,
    map_child_to_parent_1024,
)
from eval.public_rag.phase04_encoders import BGE_SMALL_SPEC, SafeGPUEncoder
from eval.public_rag.phase04_pipeline import load_doc_map
from eval.public_rag.selection import (
    CandidateDoc,
    SelectionConfig,
    select_context,
    selection_config_sha256,
    selection_module_sha256,
)

DATA_DIR = Path("/usr/agent/Antigravity-PublicRAG-data/techqa")
FUSION_RESULTS = Path("/usr/agent/Antigravity-Fusion-results")
FROZEN_FILE = FUSION_RESULTS / "frozen_fusion_config.json"

W_GRID = (0.0, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0)
K_GRID = (10, 30, 60)
ADAPTIVE_RULES = (
    "adapt_chunk_tech_ov_k30",
    "adapt_doc_tech_ov_k30",
    "adapt_chunk_gate_k30",
    "adapt_doc_gate_k60",
)


def pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    return round(float(s[min(len(s) - 1, max(0, math.ceil(p * len(s)) - 1))]), 3)


def sha_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_selection_cache_and_eval(
    *,
    arm_name: str,
    split_name: str,
    top100_rows: list[dict[str, Any]],
    train_records: dict[str, dict[str, Any]],
    doc_map: dict[str, str],
    small_tok: Any,
    doc_offsets_cache: dict[str, list[tuple[int, int]]],
    sel_cache: dict[tuple, dict[str, Any]],
    rank_fn: Any,
    context_mode: str,
    sel_cfg_std: SelectionConfig,
    sel_cfg_gt2k: SelectionConfig,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run one fusion + context mode arm across all queries using (qid, ordered_anchors, mode) cache."""

    def _get_offsets(did: str) -> list[tuple[int, int]]:
        if did not in doc_offsets_cache:
            doc_offsets_cache[did] = compute_token_offsets(small_tok, doc_map[did])
        return doc_offsets_cache[did]

    out_rows: list[dict[str, Any]] = []
    for raw_r in top100_rows:
        qid = raw_r["id"]
        rec = train_records[qid]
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

        t_f0 = perf_counter()
        ranked_docs, arm_meta = rank_fn(raw_r, question)
        fusion_ms = (perf_counter() - t_f0) * 1000.0

        top10_ids = [d["parent_doc_id"] for d in ranked_docs[:10]]
        top5 = ranked_docs[:5]
        top5_ids = [d["parent_doc_id"] for d in top5]

        # Retrieval rank metrics
        if not is_imp and gold_docs:
            first_rank = next((i for i, d in enumerate(top10_ids, start=1) if d in gold_docs), None)
            r5 = float(len(set(top10_ids[:5]) & gold_docs) / len(gold_docs))
            r10 = float(len(set(top10_ids[:10]) & gold_docs) / len(gold_docs))
            mrr10 = (1.0 / first_rank) if (first_rank is not None and first_rank <= 10) else 0.0
        else:
            first_rank, r5, r10, mrr10 = None, 0.0, 0.0, 0.0

        # Build anchor tuple for selection cache key
        anchor_sig = tuple(
            (d["parent_doc_id"], int(d["char_start"]), int(d["char_end"]), int(d["tok_start"]), int(d["tok_end"]))
            for d in top5
        )
        cache_key = (qid, anchor_sig, context_mode)

        if cache_key in sel_cache:
            cached_sel = sel_cache[cache_key]
            sel_cache_hit = True
            sel_ms_real = cached_sel["sel_ms"]
            sel_ms_wall = 0.0
            offsets_payload = cached_sel["offsets_payload"]
            actual_chars = cached_sel["actual_chars"]
            rendered_ctx = cached_sel["rendered_context"]
            doc_spans = cached_sel["doc_spans"]
        else:
            sel_cache_hit = False
            t_s0 = perf_counter()
            if context_mode == "child256_raw":
                cands = [
                    CandidateDoc(i + 1, doc_map[d["parent_doc_id"]], int(d["char_start"]), int(d["char_end"]))
                    for i, d in enumerate(top5)
                ]
                sres = select_context(question, cands, "baseline_single_chunk", sel_cfg_std)
                doc_spans = sres.doc_spans
                rendered_ctx = sres.rendered_context
                actual_chars = sres.total_chars
                per_doc_chars = sres.per_doc_chars
            elif context_mode == "child256_sel":
                cands = [
                    CandidateDoc(i + 1, doc_map[d["parent_doc_id"]], int(d["char_start"]), int(d["char_end"]))
                    for i, d in enumerate(top5)
                ]
                sres = select_context(question, cands, "section_query_select", sel_cfg_std)
                doc_spans = sres.doc_spans
                rendered_ctx = sres.rendered_context
                actual_chars = sres.total_chars
                per_doc_chars = sres.per_doc_chars
            elif context_mode in ("parent1024_cap2000_raw", "parent1024_cap2000_sel", "parent1024_gt2000_raw", "parent1024_gt2000_sel"):
                parent_inputs = []
                for d in top5:
                    did = d["parent_doc_id"]
                    dtxt = doc_map[did]
                    offs = _get_offsets(did)
                    ps, pe, _, _ = map_child_to_parent_1024(dtxt, offs, int(d["tok_start"]), int(d["tok_end"]), 1024)
                    parent_inputs.append((ps, pe, int(d["char_start"]), int(d["char_end"])))

                if context_mode == "parent1024_cap2000_raw":
                    b_spans = allocate_bounded_parent_spans(parent_inputs, max_total_chars=10000, sep_len=1, initial_per_doc_cap=2000)
                    doc_spans = [[sp] for sp in b_spans]
                    passages = [doc_map[d["parent_doc_id"]][s:e] for d, (s, e) in zip(top5, b_spans, strict=True)]
                    rendered_ctx = "\n".join(passages)
                    actual_chars = len(rendered_ctx)
                    per_doc_chars = [e - s for s, e in b_spans]
                elif context_mode == "parent1024_cap2000_sel":
                    cands = [
                        CandidateDoc(
                            i + 1,
                            doc_map[d["parent_doc_id"]],
                            *bound_parent_span_around_child(ps, pe, cs, ce, 2000),
                        )
                        for i, (d, (ps, pe, cs, ce)) in enumerate(zip(top5, parent_inputs, strict=True))
                    ]
                    sres = select_context(question, cands, "section_query_select", sel_cfg_std)
                    doc_spans = sres.doc_spans
                    rendered_ctx = sres.rendered_context
                    actual_chars = sres.total_chars
                    per_doc_chars = sres.per_doc_chars
                elif context_mode == "parent1024_gt2000_raw":
                    b_spans = allocate_rank_weighted_parent_spans(
                        parent_inputs, max_total_chars=10000, sep_len=1, rank_caps=(3400, 2600, 1800, 1200, 996)
                    )
                    doc_spans = [[sp] for sp in b_spans]
                    passages = [doc_map[d["parent_doc_id"]][s:e] for d, (s, e) in zip(top5, b_spans, strict=True)]
                    rendered_ctx = "\n".join(passages)
                    actual_chars = len(rendered_ctx)
                    per_doc_chars = [e - s for s, e in b_spans]
                else:  # parent1024_gt2000_sel
                    b_spans = allocate_rank_weighted_parent_spans(
                        parent_inputs, max_total_chars=10000, sep_len=1, rank_caps=(3400, 2600, 1800, 1200, 996)
                    )
                    cands = [
                        CandidateDoc(i + 1, doc_map[d["parent_doc_id"]], s, e)
                        for i, (d, (s, e)) in enumerate(zip(top5, b_spans, strict=True))
                    ]
                    sres = select_context(question, cands, "section_query_select", sel_cfg_gt2k)
                    doc_spans = sres.doc_spans
                    rendered_ctx = sres.rendered_context
                    actual_chars = sres.total_chars
                    per_doc_chars = sres.per_doc_chars
            else:
                raise ValueError(f"Unknown context_mode: {context_mode}")

            sel_ms_real = (perf_counter() - t_s0) * 1000.0
            sel_ms_wall = sel_ms_real
            offsets_payload = [
                {
                    "rank": idx + 1,
                    "parent_doc_id": top5_ids[idx],
                    "intervals": [[s, e] for s, e in sp],
                    "doc_chars": per_doc_chars[idx],
                }
                for idx, sp in enumerate(doc_spans)
            ]
            sel_cache[cache_key] = {
                "sel_ms": sel_ms_real,
                "offsets_payload": offsets_payload,
                "actual_chars": actual_chars,
                "rendered_context": rendered_ctx,
                "doc_spans": doc_spans,
            }

        assert actual_chars <= 10000, (arm_name, qid, actual_chars)

        gs = False
        as_ = False
        if ref_norm:
            for did, sp in zip(top5_ids, doc_spans, strict=True):
                dtxt = doc_map[did]
                for s, e in sp:
                    if ref_norm in normalize_text(dtxt[s:e]):
                        as_ = True
                        if did in gold_docs:
                            gs = True
        jc = bool(ref_norm and (ref_norm in normalize_text(rendered_ctx)))

        w_used = float(arm_meta.get("w_bm25", 0.0))
        q_embed_real = float(raw_r["query_embed_ms"]) if w_used < 1.0 else 0.0
        ret_ms = (
            (float(raw_r["bm25_ms"]) if w_used > 0.0 else 0.0)
            + (float(raw_r["dense_ms"]) if w_used < 1.0 else 0.0)
            + fusion_ms
        )
        real_total_ms = q_embed_real + ret_ms + sel_ms_real
        replay_total_ms = fusion_ms + sel_ms_wall

        row_dict: dict[str, Any] = {
            "id": qid,
            "arm": arm_name,
            "split": split_name,
            "context_mode": context_mode,
            "is_impossible": is_imp,
            "missing_reference_answer": missing_ref,
            "answer_only_after_2000": after_2000,
            "gold_doc_ids": sorted(gold_docs),
            "top10_doc_ids": top10_ids,
            "top5_doc_ids": top5_ids,
            "gold_in_top5": bool(gold_docs & set(top5_ids)),
            "selected_offsets": offsets_payload,
            "actual_chars": actual_chars,
            "gold_single_span_contains": gs,
            "any_single_span_contains": as_,
            "joined_context_contains": jc,
            "selection_cache_hit": sel_cache_hit,
            "real_query_embed_ms": round(q_embed_real, 3),
            "real_retrieval_ms": round(ret_ms, 3),
            "real_selection_ms": round(sel_ms_real, 3),
            "real_end_to_end_ms": round(real_total_ms, 3),
            "replay_end_to_end_ms": round(replay_total_ms, 3),
            **arm_meta,
        }
        if not is_imp:
            row_dict.update({
                "first_rank": first_rank,
                "recall_at_5": r5,
                "recall_at_10": r10,
                "mrr_at_10": mrr10,
            })
        out_rows.append(row_dict)

    summary = summarize_rows(out_rows)
    return out_rows, summary


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ans = [r for r in rows if not r["is_impossible"]]
    refs = [r for r in ans if not r["missing_reference_answer"]]
    a2k = [r for r in refs if r["answer_only_after_2000"]]
    top5 = [r for r in refs if r["gold_in_top5"]]

    n_ans = max(1, len(ans))
    n_ref = max(1, len(refs))
    n_a2k = max(1, len(a2k))
    n_t5 = max(1, len(top5))

    return {
        "total_n": len(rows),
        "answerable_n": len(ans),
        "refs_n": len(refs),
        "a2k_n": len(a2k),
        "top5_refs_n": len(top5),
        "recall_at_5": round(sum(r["recall_at_5"] for r in ans) / n_ans, 4),
        "recall_at_10": round(sum(r["recall_at_10"] for r in ans) / n_ans, 4),
        "mrr_at_10": round(sum(r["mrr_at_10"] for r in ans) / n_ans, 4),
        "gold_single_span_n": sum(1 for r in refs if r["gold_single_span_contains"]),
        "gold_single_span_rate": round(sum(1 for r in refs if r["gold_single_span_contains"]) / n_ref, 4),
        "any_single_span_n": sum(1 for r in refs if r["any_single_span_contains"]),
        "joined_context_n": sum(1 for r in refs if r["joined_context_contains"]),
        "cond_top5_gs_n": sum(1 for r in top5 if r["gold_single_span_contains"]),
        "cond_top5_gs_rate": round(sum(1 for r in top5 if r["gold_single_span_contains"]) / n_t5, 4),
        "a2k_gs_n": sum(1 for r in a2k if r["gold_single_span_contains"]),
        "a2k_gs_rate": round(sum(1 for r in a2k if r["gold_single_span_contains"]) / n_a2k, 4),
        "chars_mean": round(sum(r["actual_chars"] for r in rows) / max(1, len(rows)), 1),
        "chars_p50": pct([float(r["actual_chars"]) for r in rows], 0.50),
        "chars_p95": pct([float(r["actual_chars"]) for r in rows], 0.95),
        "chars_max": max((r["actual_chars"] for r in rows), default=0),
        "selection_cache_hits": sum(1 for r in rows if r["selection_cache_hit"]),
        "real_e2e_ms_p50": pct([r["real_end_to_end_ms"] for r in rows], 0.50),
        "real_e2e_ms_p95": pct([r["real_end_to_end_ms"] for r in rows], 0.95),
        "real_ret_ms_p50": pct([r["real_retrieval_ms"] for r in rows], 0.50),
        "real_ret_ms_p95": pct([r["real_retrieval_ms"] for r in rows], 0.95),
        "replay_e2e_ms_p50": pct([r["replay_end_to_end_ms"] for r in rows], 0.50),
        "replay_e2e_ms_p95": pct([r["replay_end_to_end_ms"] for r in rows], 0.95),
    }


def analyze_same_doc_diff_chunks(
    top100_rows: list[dict[str, Any]],
    train_records: dict[str, dict[str, Any]],
    *,
    w_bm25: float,
    k: int,
) -> dict[str, Any]:
    """Compare chunk-level vs doc-level RRF when BM25 & Dense hit DIFFERENT chunks of the same gold doc."""
    stats = Counter()
    rank_changes = Counter()
    examples_improved: list[dict[str, Any]] = []
    examples_worsened: list[dict[str, Any]] = []

    for r in top100_rows:
        qid = r["id"]
        rec = train_records[qid]
        if rec.get("is_impossible"):
            continue
        gold_docs = {c["filename"] for c in (rec.get("contexts") or []) if c.get("filename")}
        if not gold_docs:
            continue

        # First-hit chunk of gold doc in each arm's top100
        b_first = next((x for x in r["bm25_top100"] if x["parent_doc_id"] in gold_docs), None)
        d_first = next((x for x in r["dense_top100"] if x["parent_doc_id"] in gold_docs), None)
        stats["answerable_total"] += 1
        if b_first and d_first:
            stats["both_top100_have_gold"] += 1
            same_cid = b_first["chunk_id"] == d_first["chunk_id"]
            if same_cid:
                stats["same_chunk_both_arms"] += 1
            else:
                stats["diff_chunk_same_gold_doc"] += 1

            c_res = chunk_level_weighted_rrf(r["bm25_top100"], r["dense_top100"], w_bm25=w_bm25, k=k, top_k_docs=100)
            d_res = doc_level_weighted_rrf(r["bm25_top100"], r["dense_top100"], w_bm25=w_bm25, k=k, top_k_docs=100)
            c_rk = next((i for i, x in enumerate(c_res, 1) if x["parent_doc_id"] in gold_docs), 999)
            d_rk = next((i for i, x in enumerate(d_res, 1) if x["parent_doc_id"] in gold_docs), 999)
            if not same_cid:
                if d_rk < c_rk:
                    rank_changes["diff_chunk_doc_rrf_rank_improved"] += 1
                    if len(examples_improved) < 8:
                        examples_improved.append({
                            "id": qid,
                            "gold": b_first["parent_doc_id"],
                            "bm25_hit": [b_first["chunk_id"], b_first["rank"]],
                            "dense_hit": [d_first["chunk_id"], d_first["rank"]],
                            "chunk_rrf_rank": c_rk,
                            "doc_rrf_rank": d_rk,
                        })
                elif d_rk > c_rk:
                    rank_changes["diff_chunk_doc_rrf_rank_worsened"] += 1
                    if len(examples_worsened) < 8:
                        examples_worsened.append({
                            "id": qid,
                            "gold": b_first["parent_doc_id"],
                            "bm25_hit": [b_first["chunk_id"], b_first["rank"]],
                            "dense_hit": [d_first["chunk_id"], d_first["rank"]],
                            "chunk_rrf_rank": c_rk,
                            "doc_rrf_rank": d_rk,
                        })
                else:
                    rank_changes["diff_chunk_rank_tied"] += 1

    return {
        "w_bm25": w_bm25,
        "k": k,
        "counts": dict(stats),
        "diff_chunk_rank_changes": dict(rank_changes),
        "examples_improved": examples_improved,
        "examples_worsened": examples_worsened,
    }


def make_specs_for_run(split_name: str, eval_only_selected: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []

    # Group A: Qwen dense_only AND orig chunk_rrf (w=0.5, k=60) across 6 context modes
    for base_name, w, k in [("qwen_dense", 0.0, 60), ("orig_chunk_rrf", 0.5, 60)]:
        for mode in (
            "child256_raw",
            "child256_sel",
            "parent1024_cap2000_raw",
            "parent1024_cap2000_sel",
            "parent1024_gt2000_raw",
            "parent1024_gt2000_sel",
        ):
            specs.append({
                "group": "A",
                "arm_name": f"A_{base_name}__{mode}",
                "fusion_level": "chunk",
                "w_bm25": w,
                "k": k,
                "context_mode": mode,
                "save_cases": True,
            })

    if split_name == "dev":
        # Full B/C (chunk_rrf) & D (doc_rrf) grids on dev
        for lvl, grp in [("chunk", "BC"), ("doc", "D")]:
            for w in W_GRID:
                ks = (60,) if w in (0.0, 1.0) else K_GRID
                for k in ks:
                    specs.append({
                        "group": grp,
                        "arm_name": f"{grp}_{lvl}_w{int(round(w*10))}_k{k}",
                        "fusion_level": lvl,
                        "w_bm25": w,
                        "k": k,
                        "context_mode": "child256_sel",
                        "save_cases": w in (0.0, 0.2, 0.3, 0.4, 0.5, 1.0),
                    })
        # Group E: Adaptive rules on dev
        for rule in ADAPTIVE_RULES:
            specs.append({
                "group": "E",
                "arm_name": f"E_{rule}",
                "fusion_level": "adaptive",
                "adaptive_rule": rule,
                "context_mode": "child256_sel",
                "save_cases": True,
            })
    else:
        assert eval_only_selected is not None
        # Pre-registered baselines + representative ablations + dev-frozen winners (no full Cartesian product)
        # Baselines already in Group A: qwen_dense__child256_sel, orig_chunk_rrf__child256_sel; add pure BM25 baseline
        specs.append({
            "group": "BC",
            "arm_name": "BC_chunk_w10_k60",
            "fusion_level": "chunk",
            "w_bm25": 1.0,
            "k": 60,
            "context_mode": "child256_sel",
            "save_cases": True,
        })
        # Representative ablations across w at frozen k, and across k at w=0.3 and w=0.5, plus doc vs chunk counterparts
        seen_names = {s["arm_name"] for s in specs}
        rep_points = []
        best_k_bc = int(eval_only_selected["B_best_chunk_rrf"]["k"])
        best_w_bc = float(eval_only_selected["B_best_chunk_rrf"]["w_bm25"])
        best_k_d = int(eval_only_selected["D_best_doc_rrf"]["k"])
        best_w_d = float(eval_only_selected["D_best_doc_rrf"]["w_bm25"])

        for w in (0.2, 0.3, 0.4, 0.5, 0.7):
            rep_points.append(("BC", "chunk", w, best_k_bc))
            rep_points.append(("D", "doc", w, best_k_d))
        for k in K_GRID:
            rep_points.append(("BC", "chunk", 0.3, k))
            rep_points.append(("BC", "chunk", 0.5, k))
            rep_points.append(("D", "doc", 0.3, k))
            rep_points.append(("D", "doc", 0.5, k))
        rep_points.append(("BC", "chunk", best_w_bc, best_k_bc))
        rep_points.append(("D", "doc", best_w_d, best_k_d))

        for grp, lvl, w, k in rep_points:
            aname = f"{grp}_{lvl}_w{int(round(w*10))}_k{k}"
            if aname in seen_names:
                continue
            seen_names.add(aname)
            specs.append({
                "group": grp,
                "arm_name": aname,
                "fusion_level": lvl,
                "w_bm25": w,
                "k": k,
                "context_mode": "child256_sel",
                "save_cases": True,
            })

        # Dev-frozen adaptive winner (plus best chunk/doc adaptive contrast if different)
        best_e = eval_only_selected["E_best_adaptive"]["adaptive_rule"]
        for rule in sorted({best_e, "adapt_chunk_tech_ov_k30", "adapt_doc_tech_ov_k30"}):
            specs.append({
                "group": "E",
                "arm_name": f"E_{rule}",
                "fusion_level": "adaptive",
                "adaptive_rule": rule,
                "context_mode": "child256_sel",
                "save_cases": True,
            })
    return specs


def main() -> None:
    parser = argparse.ArgumentParser(description="Antigravity-Fusion Offline Evaluation")
    parser.add_argument("--split", required=True, choices=["dev", "eval"])
    args = parser.parse_args()

    train_records = {r["id"]: r for r in json.loads((DATA_DIR / "train.json").read_text(encoding="utf-8"))}
    doc_map = load_doc_map()
    small_tok = SafeGPUEncoder(BGE_SMALL_SPEC, device="cpu").tokenizer
    top100_rows = json.loads((FUSION_RESULTS / f"raw_top100_{args.split}.json").read_text(encoding="utf-8"))

    sel_cfg_std = SelectionConfig()
    sel_cfg_gt2k = SelectionConfig(max_base_passage_chars=3400, rank_floors=(2400, 2000, 1600, 1200, 1000))

    frozen_cfg = None
    if args.split == "eval":
        if not FROZEN_FILE.exists():
            raise FileNotFoundError(f"Must run --split dev before --split eval! Missing {FROZEN_FILE}")
        frozen_cfg = json.loads(FROZEN_FILE.read_text(encoding="utf-8"))
        assert frozen_cfg["hashes"]["selection_module_sha256"] == selection_module_sha256()
        assert frozen_cfg["hashes"]["selection_config_sha256"] == selection_config_sha256(sel_cfg_std)
        assert frozen_cfg["hashes"]["fusion_algorithms_sha256"] == sha_file(ROOT / "eval/public_rag/fusion_algorithms.py")
        assert frozen_cfg["hashes"]["fusion_runner_sha256"] == sha_file(ROOT / "eval/public_rag/fusion_runner.py")
        print("[fusion] Verified frozen hashes for one-shot eval replay.", flush=True)

    specs = make_specs_for_run(args.split, frozen_cfg)
    doc_offsets_cache: dict[str, list[tuple[int, int]]] = {}
    sel_cache: dict[tuple, dict[str, Any]] = {}
    summaries: dict[str, Any] = {}

    for sp in specs:
        lvl = sp["fusion_level"]
        if lvl == "chunk":
            w, k = float(sp["w_bm25"]), int(sp["k"])
            def _rf(raw_r: dict[str, Any], q: str, _w=w, _k=k) -> tuple[list[dict[str, Any]], dict[str, Any]]:
                res = chunk_level_weighted_rrf(raw_r["bm25_top100"], raw_r["dense_top100"], w_bm25=_w, k=_k, top_k_docs=10)
                return res, {"w_bm25": _w, "w_dense": round(1.0 - _w, 2), "k": _k, "fusion_level": "chunk"}
        elif lvl == "doc":
            w, k = float(sp["w_bm25"]), int(sp["k"])
            def _rf(raw_r: dict[str, Any], q: str, _w=w, _k=k) -> tuple[list[dict[str, Any]], dict[str, Any]]:
                res = doc_level_weighted_rrf(raw_r["bm25_top100"], raw_r["dense_top100"], w_bm25=_w, k=_k, top_k_docs=10)
                return res, {"w_bm25": _w, "w_dense": round(1.0 - _w, 2), "k": _k, "fusion_level": "doc"}
        else:
            rule = sp["adaptive_rule"]
            def _rf(raw_r: dict[str, Any], q: str, _rule=rule) -> tuple[list[dict[str, Any]], dict[str, Any]]:
                feats = extract_observable_features(q, raw_r["bm25_top100"], raw_r["dense_top100"])
                w, k, fl = adaptive_rrf_params(_rule, feats)
                if fl == "doc":
                    res = doc_level_weighted_rrf(raw_r["bm25_top100"], raw_r["dense_top100"], w_bm25=w, k=k, top_k_docs=10)
                else:
                    res = chunk_level_weighted_rrf(raw_r["bm25_top100"], raw_r["dense_top100"], w_bm25=w, k=k, top_k_docs=10)
                return res, {"w_bm25": w, "w_dense": round(1.0 - w, 2), "k": k, "fusion_level": fl, "adaptive_rule": _rule, **feats}

        rows, sm = build_selection_cache_and_eval(
            arm_name=sp["arm_name"],
            split_name=args.split,
            top100_rows=top100_rows,
            train_records=train_records,
            doc_map=doc_map,
            small_tok=small_tok,
            doc_offsets_cache=doc_offsets_cache,
            sel_cache=sel_cache,
            rank_fn=_rf,
            context_mode=sp["context_mode"],
            sel_cfg_std=sel_cfg_std,
            sel_cfg_gt2k=sel_cfg_gt2k,
        )
        summaries[sp["arm_name"]] = {"spec": sp, "metrics": sm}
        if sp.get("save_cases"):
            (FUSION_RESULTS / f"cases_{args.split}_{sp['arm_name']}.json").write_text(
                json.dumps(rows, ensure_ascii=False) + "\n", encoding="utf-8"
            )
        print(
            f"  [{args.split}] {sp['arm_name']:42s} | gs={sm['gold_single_span_n']}/{sm['refs_n']} ({100*sm['gold_single_span_rate']:.2f}%) "
            f"| R@5={sm['recall_at_5']:.4f} R@10={sm['recall_at_10']:.4f} MRR={sm['mrr_at_10']:.4f} "
            f"| a2k={sm['a2k_gs_n']}/{sm['a2k_n']} | chars={sm['chars_mean']} | hit={sm['selection_cache_hits']}/{sm['total_n']}",
            flush=True,
        )

    # Doc-vs-Chunk same-doc different-chunk diagnostics
    diag = {
        "w05_k60": analyze_same_doc_diff_chunks(top100_rows, train_records, w_bm25=0.5, k=60),
        "w03_k30": analyze_same_doc_diff_chunks(top100_rows, train_records, w_bm25=0.3, k=30),
        "w03_k60": analyze_same_doc_diff_chunks(top100_rows, train_records, w_bm25=0.3, k=60),
    }
    (FUSION_RESULTS / f"diagnostics_doc_vs_chunk_{args.split}.json").write_text(
        json.dumps(diag, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    out_summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "split": args.split,
        "note": "Post-summary exploratory fusion analysis reusing existing Qwen3-0.6B B_tok256_ov48 vectors & BM25 sqlite.",
        "unique_selection_cache_entries": len(sel_cache),
        "summaries": summaries,
    }
    (FUSION_RESULTS / f"summary_fusion_{args.split}.json").write_text(
        json.dumps(out_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    if args.split == "dev":
        def _rank_key(item: tuple[str, dict[str, Any]]) -> tuple:
            name, d = item
            m = d["metrics"]
            sp = d["spec"]
            # Tie-breaker: gs desc -> R@5 desc -> MRR@10 desc -> simpler/lower complexity
            is_adapt = 1 if sp["fusion_level"] == "adaptive" else 0
            is_pure = 0 if sp.get("w_bm25") in (0.0, 1.0) else 1
            return (m["gold_single_span_n"], m["recall_at_5"], m["mrr_at_10"], -is_adapt, -is_pure, -len(name))

        bc_items = [(n, d) for n, d in summaries.items() if d["spec"]["group"] == "BC" and d["spec"].get("w_bm25") not in (0.0, 1.0)]
        d_items = [(n, d) for n, d in summaries.items() if d["spec"]["group"] == "D" and d["spec"].get("w_bm25") not in (0.0, 1.0)]
        e_items = [(n, d) for n, d in summaries.items() if d["spec"]["group"] == "E"]
        a_items = [(n, d) for n, d in summaries.items() if d["spec"]["group"] == "A"]
        all_items = list(summaries.items())

        best_a = max(a_items, key=_rank_key)
        best_bc = max(bc_items, key=_rank_key)
        best_d = max(d_items, key=_rank_key)
        best_e = max(e_items, key=_rank_key)
        best_all = max(all_items, key=_rank_key)

        frozen = {
            "frozen_at": datetime.now(timezone.utc).isoformat(),
            "selection_criterion": "gold_single_span_n -> recall_at_5 -> mrr_at_10 -> lower complexity",
            "A_best": {"arm_name": best_a[0], **best_a[1]["spec"], "dev_metrics": best_a[1]["metrics"]},
            "B_best_chunk_rrf": {"arm_name": best_bc[0], **best_bc[1]["spec"], "dev_metrics": best_bc[1]["metrics"]},
            "D_best_doc_rrf": {"arm_name": best_d[0], **best_d[1]["spec"], "dev_metrics": best_d[1]["metrics"]},
            "E_best_adaptive": {"arm_name": best_e[0], **best_e[1]["spec"], "dev_metrics": best_e[1]["metrics"]},
            "overall_dev_winner": {"arm_name": best_all[0], **best_all[1]["spec"], "dev_metrics": best_all[1]["metrics"]},
            "hashes": {
                "selection_module_sha256": selection_module_sha256(),
                "selection_config_sha256": selection_config_sha256(sel_cfg_std),
                "fusion_algorithms_sha256": sha_file(ROOT / "eval/public_rag/fusion_algorithms.py"),
                "fusion_runner_sha256": sha_file(ROOT / "eval/public_rag/fusion_runner.py"),
            },
        }
        FROZEN_FILE.write_text(json.dumps(frozen, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"[fusion] FROZEN dev winners: A={best_a[0]}, BC={best_bc[0]}, D={best_d[0]}, E={best_e[0]}, OVERALL={best_all[0]}")


if __name__ == "__main__":
    main()
