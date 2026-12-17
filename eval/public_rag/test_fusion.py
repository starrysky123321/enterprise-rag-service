#!/usr/bin/env python3
"""Unit tests for fusion_algorithms.py: zero-weight isolation, same-doc different-chunk RRF, parent caps."""
from __future__ import annotations

from eval.public_rag.fusion_algorithms import (
    adaptive_rrf_params,
    allocate_rank_weighted_parent_spans,
    chunk_level_weighted_rrf,
    doc_level_weighted_rrf,
    extract_observable_features,
)


def _mk(cid: str, did: str, rk: int, s: int = 0, e: int = 100) -> dict:
    return {
        "rank": rk,
        "chunk_id": cid,
        "score": 1.0 / rk,
        "parent_doc_id": did,
        "char_start": s,
        "char_end": e,
        "tok_start": 0,
        "tok_end": 50,
    }


def test_zero_weight_arm_does_not_introduce_candidates() -> None:
    bm25 = [_mk("b_only::c0", "b_only.txt", 1), _mk("shared::c0", "shared.txt", 2)]
    dense = [_mk("d_only::c0", "d_only.txt", 1), _mk("shared::c0", "shared.txt", 2)]

    d_res = chunk_level_weighted_rrf(bm25, dense, w_bm25=0.0, k=60, top_k_docs=10)
    assert [x["parent_doc_id"] for x in d_res] == ["d_only.txt", "shared.txt"]

    b_res = chunk_level_weighted_rrf(bm25, dense, w_bm25=1.0, k=60, top_k_docs=10)
    assert [x["parent_doc_id"] for x in b_res] == ["b_only.txt", "shared.txt"]

    d_doc = doc_level_weighted_rrf(bm25, dense, w_bm25=0.0, k=60, top_k_docs=10)
    assert [x["parent_doc_id"] for x in d_doc] == ["d_only.txt", "shared.txt"]


def test_same_doc_different_chunks_doc_rrf_promotes_and_keeps_original_offset() -> None:
    """When BM25 hits gold::c0 and Dense hits gold::c5, doc_rrf sums both onto gold.txt."""
    bm25 = [
        _mk("other_b::c0", "other_b.txt", 1, 0, 500),
        _mk("gold::c0", "gold.txt", 2, 0, 500),
    ]
    dense = [
        _mk("other_d::c0", "other_d.txt", 1, 0, 500),
        _mk("gold::c5", "gold.txt", 2, 1200, 1750),
    ]
    # In chunk_rrf (w=0.4, k=10), other_d::c0 gets 0.6/11=0.0545 while gold::c5 only gets 0.6/12=0.0500
    c_res = chunk_level_weighted_rrf(bm25, dense, w_bm25=0.4, k=10, top_k_docs=5)
    assert c_res[0]["parent_doc_id"] == "other_d.txt"

    # In doc_rrf (w=0.4, k=10), gold.txt gets 0.4/12 + 0.6/12 = 1/12 = 0.0833 > other_d (0.0545)
    d_res = doc_level_weighted_rrf(bm25, dense, w_bm25=0.4, k=10, top_k_docs=5)
    assert d_res[0]["parent_doc_id"] == "gold.txt"
    # Anchor rule picks dense chunk (0.6/12 > 0.4/12) and preserves exact original offset [1200, 1750]
    assert d_res[0]["chunk_id"] == "gold::c5"
    assert (d_res[0]["char_start"], d_res[0]["char_end"]) == (1200, 1750)


def test_rank_weighted_parent_allows_over_2000_within_10000_total() -> None:
    parent_inputs = [(0, 4600, 1500, 2600) for _ in range(5)]
    spans = allocate_rank_weighted_parent_spans(
        parent_inputs, max_total_chars=10000, sep_len=1, rank_caps=(3400, 2600, 1800, 1200, 996)
    )
    assert (spans[0][1] - spans[0][0]) == 3400
    assert (spans[1][1] - spans[1][0]) == 2600
    total_with_sep = sum(e - s for s, e in spans) + 4
    assert total_with_sep == 10000


def test_observable_features_and_adaptive_rules_use_no_labels() -> None:
    bm25 = [_mk("d1::c0", "d1.txt", 1), _mk("d2::c0", "d2.txt", 2)]
    dense = [_mk("d1::c1", "d1.txt", 1), _mk("d2::c2", "d2.txt", 2)]
    feats = extract_observable_features("Getting AMQ8884 with -Xcompressedrefs", bm25, dense)
    assert feats["has_error_code"] is True
    assert feats["has_cli_flag"] is True
    assert feats["overlap_top10"] == 2
    w, k, lvl = adaptive_rrf_params("adapt_chunk_tech_ov_k30", feats)
    assert (w, k, lvl) == (0.35, 30, "chunk")
