#!/usr/bin/env python3
"""Unit tests for eval/public_rag/selection.py: isolation, tail preservation, interval merge, budget cap."""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

from eval.public_rag.chunking import normalize_text
from eval.public_rag.selection import (
    CandidateDoc,
    SelectionConfig,
    merge_intervals,
    rendered_length,
    segment_document,
    select_context,
    selection_config_sha256,
    selection_module_sha256,
)


def test_selection_module_has_strict_isolation_and_no_leakage_identifiers() -> None:
    src_path = Path(__file__).with_name("selection.py")
    src = src_path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    forbidden = {
        "gold_doc_ids",
        "is_impossible",
        "answer_only_after_2000",
        "missing_reference_answer",
        "train.json",
        "techqa_frozen_split",
        "qid",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            assert node.id not in forbidden, f"Forbidden identifier in selection.py: {node.id}"
        elif isinstance(node, ast.Attribute):
            assert node.attr not in forbidden, f"Forbidden attribute in selection.py: {node.attr}"
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            for f in forbidden:
                assert f not in node.value, f"Forbidden string in selection.py: {f}"

    fields = set(CandidateDoc.__dataclass_fields__.keys())
    assert fields == {"rank", "text", "hit_start", "hit_end"}


def test_long_paragraph_slicing_never_drops_tail() -> None:
    para = ("word " * 680) + "TAIL_FIX_TOKEN_XYZ"
    doc = "Title: Long Doc\n\nRESOLVING THE PROBLEM\n\n" + para
    units = segment_document(doc, max_unit_chars=1000, overlap_chars=200)
    assert units
    covered_end = max(u.char_end for u in units)
    assert covered_end == len(doc)
    assert any("TAIL_FIX_TOKEN_XYZ" in doc[u.char_start : u.char_end] for u in units)
    assert any(u.section_tier == 2 for u in units)


def test_merge_intervals_deduplicates_and_merges_adjacent() -> None:
    merged = merge_intervals([(100, 300), (250, 400), (405, 500), (700, 900), (100, 300)], merge_gap=8)
    assert merged == [(100, 500), (700, 900)]


def test_strict_10000_budget_including_separators_across_all_strategies() -> None:
    cfg = SelectionConfig(max_total_chars=10000, span_sep="\n")
    long_doc = (
        "Title: Test\n\nSYMPTOM\n\n"
        + ("alpha beta gamma " * 140)
        + "\n\nRESOLVING THE PROBLEM\n\n"
        + ("run fixcmd_99 to resolve error " * 80)
    )
    cands = [CandidateDoc(rank=i + 1, text=long_doc, hit_start=0, hit_end=2000) for i in range(5)]
    sec_res = select_context("How to fix error with fixcmd_99?", cands, "section_query_select", cfg)
    assert sec_res.total_chars <= 10000
    assert len(sec_res.rendered_context) == sec_res.total_chars

    for strat in (
        "baseline_single_chunk",
        "adjacent_expand",
        "section_query_select",
        "head_fill_equal_budget",
        "head_fill_greedy_10k",
    ):
        res = select_context("How to fix error with fixcmd_99?", cands, strat, cfg)
        assert res.total_chars <= 10000, f"{strat} exceeded 10000: {res.total_chars}"
        assert len(res.rendered_context) == res.total_chars
        assert rendered_length(res.doc_spans, cfg.span_sep) == res.total_chars

    m1 = select_context(
        "q",
        cands,
        "head_fill_matched_per_doc",
        cfg,
        matched_per_doc_budgets=sec_res.per_doc_chars,
        matched_total_cap=sec_res.total_chars,
    )
    assert m1.total_chars <= sec_res.total_chars
    m2 = select_context("q", cands, "head_fill_matched_total", cfg, matched_total_cap=sec_res.total_chars)
    assert m2.total_chars <= sec_res.total_chars


def test_section_query_select_rescues_resolution_when_base_budget_is_full() -> None:
    cfg = SelectionConfig()
    doc1 = (
        ("SYMPTOM\n" + ("generic symptom line\n" * 110))[:2050]
        + "\n\nRESOLVING THE PROBLEM\n\nApply parameter XYZ_MODE=1 to fix crash.\n"
        + ("extra details\n" * 50)
    )
    other = "SYMPTOM\n" + ("unrelated text " * 150)
    cands = [
        CandidateDoc(rank=1, text=doc1, hit_start=0, hit_end=2000),
        CandidateDoc(rank=2, text=other, hit_start=0, hit_end=2000),
        CandidateDoc(rank=3, text=other, hit_start=0, hit_end=2000),
        CandidateDoc(rank=4, text=other, hit_start=0, hit_end=2000),
        CandidateDoc(rank=5, text=other, hit_start=0, hit_end=2000),
    ]
    adj_res = select_context("How to fix crash with XYZ_MODE?", cands, "adjacent_expand", cfg)
    sec_res = select_context("How to fix crash with XYZ_MODE?", cands, "section_query_select", cfg)

    assert "xyz_mode=1" not in normalize_text(adj_res.rendered_context)
    assert any(
        "apply parameter xyz_mode=1 to fix crash." in normalize_text(doc1[s:e])
        for s, e in sec_res.doc_spans[0]
    )
    assert sec_res.total_chars <= 10000


def test_adjacent_expand_expands_left_and_right_using_remaining_budget() -> None:
    cfg = SelectionConfig(max_total_chars=10000, adjacent_step=1700)
    doc1 = ("A" * 1000) + ("B" * 2000) + ("C" * 1000)
    short_doc = "D" * 500
    cands = [
        CandidateDoc(rank=1, text=doc1, hit_start=1000, hit_end=3000),
        CandidateDoc(rank=2, text=short_doc, hit_start=0, hit_end=500),
    ]
    res = select_context("test", cands, "adjacent_expand", cfg)
    assert res.doc_spans[0] == [(0, 4000)]
    assert res.doc_spans[1] == [(0, 500)]
    assert res.total_chars <= 10000


def test_hashes_are_deterministic() -> None:
    cfg = SelectionConfig()
    assert len(selection_module_sha256()) == 64
    assert len(selection_config_sha256(cfg)) == 64
    assert selection_config_sha256(cfg) == selection_config_sha256(SelectionConfig())
