#!/usr/bin/env python3
"""Fusion algorithms (Weighted Chunk-RRF, Doc-level RRF, Adaptive RRF, Parent-1024 Bounded Allocation).

STRICT ISOLATION:
  All fusion and selection helpers operate ONLY on (question, bm25_top100, dense_top100, doc_map).
  Zero access to qid, gold_doc_ids, answer, is_impossible, or split labels.
"""
from __future__ import annotations

import re
from collections import defaultdict
from typing import Any

from eval.public_rag.phase04_chunking import bound_parent_span_around_child

ERROR_CODE_RE = re.compile(r"\b(?:[A-Z]{2,}[0-9]{2,}[A-Z0-9]*|0x[0-9a-fA-F]+)\b")
CLI_FLAG_RE = re.compile(r"(?:^|\s)-[A-Za-z][A-Za-z0-9_:-]{1,}\b")
IDENT_RE = re.compile(r"\b(?:[A-Za-z]+_[A-Za-z0-9_]+|[a-z]+\.[a-z]+\.[a-z0-9_.]+)\b")


def chunk_level_weighted_rrf(
    bm25_top100: list[dict[str, Any]],
    dense_top100: list[dict[str, Any]],
    *,
    w_bm25: float,
    k: int,
    top_k_docs: int = 10,
) -> list[dict[str, Any]]:
    """Fuse chunk-level top-100 lists with weighted RRF, then deduplicate by parent_doc_id.

    Zero-weight arms do NOT introduce any candidates into the pool.
    """
    w_dense = 1.0 - w_bm25
    if w_bm25 <= 0.0:
        return dedup_entries_by_parent(dense_top100, top_k_docs=top_k_docs)
    if w_bm25 >= 1.0:
        return dedup_entries_by_parent(bm25_top100, top_k_docs=top_k_docs)

    scores: dict[str, float] = defaultdict(float)
    best_rank: dict[str, int] = {}
    meta: dict[str, dict[str, Any]] = {}

    for item in bm25_top100:
        cid = item["chunk_id"]
        rk = int(item["rank"])
        scores[cid] += w_bm25 / (k + rk)
        best_rank[cid] = min(best_rank.get(cid, rk), rk)
        meta[cid] = item

    for item in dense_top100:
        cid = item["chunk_id"]
        rk = int(item["rank"])
        scores[cid] += w_dense / (k + rk)
        best_rank[cid] = min(best_rank.get(cid, rk), rk)
        if cid not in meta:
            meta[cid] = item

    ranked_cids = sorted(scores.keys(), key=lambda c: (-scores[c], best_rank[c], c))
    ranked_entries = []
    for rk, cid in enumerate(ranked_cids, start=1):
        m = meta[cid]
        ranked_entries.append({
            **m,
            "fused_score": scores[cid],
            "fused_rank": rk,
        })
    return dedup_entries_by_parent(ranked_entries, top_k_docs=top_k_docs)


def dedup_entries_by_parent(entries: list[dict[str, Any]], top_k_docs: int = 10) -> list[dict[str, Any]]:
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for e in entries:
        did = e["parent_doc_id"]
        if did in seen:
            continue
        seen.add(did)
        out.append(e)
        if len(out) >= top_k_docs:
            break
    return out


def doc_level_weighted_rrf(
    bm25_top100: list[dict[str, Any]],
    dense_top100: list[dict[str, Any]],
    *,
    w_bm25: float,
    k: int,
    top_k_docs: int = 10,
) -> list[dict[str, Any]]:
    """Deduplicate each arm by full parent_doc_id FIRST, then apply weighted RRF at document level.

    Fixed anchor rule:
      - If only one arm contains parent_doc_id, use that arm's first-hit chunk offset.
      - If both arms contain parent_doc_id, pick the chunk from the arm with higher weighted RRF
        contribution (tie-breaking to Dense). Preserves exact original chunk offsets.
    """
    bm25_docs = dedup_entries_by_parent(bm25_top100, top_k_docs=100)
    dense_docs = dedup_entries_by_parent(dense_top100, top_k_docs=100)

    w_dense = 1.0 - w_bm25
    if w_bm25 <= 0.0:
        return dense_docs[:top_k_docs]
    if w_bm25 >= 1.0:
        return bm25_docs[:top_k_docs]

    doc_scores: dict[str, float] = defaultdict(float)
    bm25_info: dict[str, tuple[int, float, dict[str, Any]]] = {}
    dense_info: dict[str, tuple[int, float, dict[str, Any]]] = {}

    for doc_rk, item in enumerate(bm25_docs, start=1):
        did = item["parent_doc_id"]
        contrib = w_bm25 / (k + doc_rk)
        doc_scores[did] += contrib
        bm25_info[did] = (doc_rk, contrib, item)

    for doc_rk, item in enumerate(dense_docs, start=1):
        did = item["parent_doc_id"]
        contrib = w_dense / (k + doc_rk)
        doc_scores[did] += contrib
        dense_info[did] = (doc_rk, contrib, item)

    def _min_doc_rk(did: str) -> int:
        rks = []
        if did in bm25_info:
            rks.append(bm25_info[did][0])
        if did in dense_info:
            rks.append(dense_info[did][0])
        return min(rks)

    ranked_dids = sorted(doc_scores.keys(), key=lambda d: (-doc_scores[d], _min_doc_rk(d), d))[:top_k_docs]
    out: list[dict[str, Any]] = []
    for rk, did in enumerate(ranked_dids, start=1):
        b_ent = bm25_info.get(did)
        d_ent = dense_info.get(did)
        if d_ent is not None and (b_ent is None or d_ent[1] >= b_ent[1]):
            anchor = d_ent[2]
            anchor_source = "dense"
        else:
            assert b_ent is not None
            anchor = b_ent[2]
            anchor_source = "bm25"
        out.append({
            **anchor,
            "fused_score": doc_scores[did],
            "fused_rank": rk,
            "anchor_source": anchor_source,
        })
    return out


def allocate_rank_weighted_parent_spans(
    parent_inputs: list[tuple[int, int, int, int]],
    *,
    max_total_chars: int = 10000,
    sep_len: int = 1,
    rank_caps: tuple[int, ...] = (3400, 2600, 1800, 1200, 996),
) -> list[tuple[int, int]]:
    """Allocate parent windows allowing >2000 chars for top ranks while keeping total <= max_total_chars."""
    n = len(parent_inputs)
    if n == 0:
        return []
    sep_total = sep_len * (n - 1)
    budget = max(0, max_total_chars - sep_total)
    caps = [rank_caps[i] if i < len(rank_caps) else rank_caps[-1] for i in range(n)]
    # Scale down only if sum(caps) > budget
    if sum(caps) > budget and sum(caps) > 0:
        scale = budget / sum(caps)
        caps = [int(c * scale) for c in caps]

    spans = [
        bound_parent_span_around_child(ps, pe, cs, ce, cap)
        for (ps, pe, cs, ce), cap in zip(parent_inputs, caps, strict=True)
    ]
    rem = budget - sum(e - s for s, e in spans)
    if rem > 0:
        for i, (ps, pe, cs, ce) in enumerate(parent_inputs):
            if rem <= 0:
                break
            cur_s, cur_e = spans[i]
            cur_len = cur_e - cur_s
            parent_len = pe - ps
            if parent_len > cur_len:
                new_cap = cur_len + min(rem, parent_len - cur_len)
                ns, ne = bound_parent_span_around_child(ps, pe, cs, ce, new_cap)
                rem -= ((ne - ns) - cur_len)
                spans[i] = (ns, ne)
    return spans


def extract_observable_features(
    question: str,
    bm25_top100: list[dict[str, Any]],
    dense_top100: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute purely observable query & retrieval-overlap features (zero label access)."""
    q = question or ""
    has_error_code = bool(ERROR_CODE_RE.search(q))
    has_cli_flag = bool(CLI_FLAG_RE.search(q))
    has_ident = bool(IDENT_RE.search(q))
    has_tech_token = has_error_code or has_cli_flag or has_ident

    b_top10 = {e["parent_doc_id"] for e in dedup_entries_by_parent(bm25_top100, 10)}
    d_top10 = {e["parent_doc_id"] for e in dedup_entries_by_parent(dense_top100, 10)}
    overlap_top10 = len(b_top10 & d_top10)

    b_top5 = {e["parent_doc_id"] for e in dedup_entries_by_parent(bm25_top100, 5)}
    d_top5 = {e["parent_doc_id"] for e in dedup_entries_by_parent(dense_top100, 5)}
    overlap_top5 = len(b_top5 & d_top5)

    return {
        "has_error_code": has_error_code,
        "has_cli_flag": has_cli_flag,
        "has_ident": has_ident,
        "has_tech_token": has_tech_token,
        "overlap_top10": overlap_top10,
        "overlap_top5": overlap_top5,
        "bm25_hits": len(bm25_top100),
    }


def adaptive_rrf_params(
    rule_name: str,
    features: dict[str, Any],
) -> tuple[float, int, str]:
    """Return (w_bm25, k, fusion_level) from a preset rule using only observable features."""
    has_tech = bool(features["has_tech_token"])
    ov10 = int(features["overlap_top10"])

    if rule_name == "adapt_chunk_tech_ov_k30":
        if ov10 == 0 and not has_tech:
            return (0.15, 30, "chunk")
        if has_tech and ov10 >= 2:
            return (0.35, 30, "chunk")
        return (0.25, 30, "chunk")

    if rule_name == "adapt_doc_tech_ov_k30":
        if ov10 == 0 and not has_tech:
            return (0.15, 30, "doc")
        if has_tech and ov10 >= 2:
            return (0.35, 30, "doc")
        return (0.25, 30, "doc")

    if rule_name == "adapt_chunk_gate_k30":
        if has_tech or ov10 >= 2:
            return (0.30, 30, "chunk")
        return (0.0, 30, "chunk")

    if rule_name == "adapt_doc_gate_k60":
        if has_tech or ov10 >= 2:
            return (0.30, 60, "doc")
        return (0.0, 60, "doc")

    raise ValueError(f"Unknown adaptive rule: {rule_name}")
