#!/usr/bin/env python3
"""Unit tests for Phase 04 chunking, title-index isolation, 1024-token parent mapping, and bounded budget."""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
sys.modules["scipy"] = None

from transformers import AutoTokenizer

from eval.public_rag.chunking import context_contains_answer
from eval.public_rag.phase04_chunking import (
    allocate_bounded_parent_spans,
    build_phase04_chunks,
    chunk_doc_tokens,
    compute_token_offsets,
    map_child_to_parent_1024,
)

BGE_SMALL_SNAP = Path(
    "/root/.cache/huggingface/hub/models--BAAI--bge-small-en-v1.5/"
    "snapshots/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
)


def _tok():
    return AutoTokenizer.from_pretrained(str(BGE_SMALL_SNAP), local_files_only=True)


def test_token_chunking_preserves_exact_source_offsets_and_tail() -> None:
    tok = _tok()
    long_doc = "Title: Long Token Test\n\n" + ("alpha beta gamma delta " * 900) + "TAIL_END_MARKER_999"
    chunks, meta = chunk_doc_tokens(
        "doc_long.txt",
        long_doc,
        tok,
        strategy="B_tok256_ov48",
        window_tokens=256,
        overlap_tokens=48,
        with_title_enhancement=False,
    )
    assert meta["n_tokens"] > 3500
    assert len(chunks) > 12  # No max_chunks=12 truncation!
    assert chunks[0].char_start == 0
    assert chunks[-1].char_end == len(long_doc)
    assert "TAIL_END_MARKER_999" in long_doc[chunks[-1].char_start : chunks[-1].char_end]
    for c in chunks:
        assert c.index_text == long_doc[c.char_start : c.char_end]


def test_title_enhancement_index_only_cannot_count_as_evidence() -> None:
    tok = _tok()
    doc = "Title: SECRET_TITLE_ONLY_FIX\n\n" + ("word " * 400) + "body resolution detail"
    chunks, meta = chunk_doc_tokens(
        "doc_e.txt",
        doc,
        tok,
        strategy="E_tok256_ov48_title",
        window_tokens=256,
        overlap_tokens=48,
        with_title_enhancement=True,
        max_title_tokens=64,
    )
    assert len(chunks) >= 2
    assert meta["title_tokens"] > 0
    # Chunk 1 index_text includes title prefix for retrieval, but source slice does NOT!
    c1 = chunks[1]
    assert c1.index_text.startswith("Title: SECRET_TITLE_ONLY_FIX\n")
    assert "SECRET_TITLE_ONLY_FIX" not in doc[c1.char_start : c1.char_end]
    assert context_contains_answer([doc[c1.char_start : c1.char_end]], "SECRET_TITLE_ONLY_FIX") is False


def test_parent_1024_mapping_and_bounded_allocation() -> None:
    tok = _tok()
    doc = ("intro " * 600) + "TARGET_CHILD_ANSWER_XYZ " + ("outro " * 900)
    chunks, _ = chunk_doc_tokens(
        "doc_d.txt",
        doc,
        tok,
        strategy="B_tok256_ov48",
        window_tokens=256,
        overlap_tokens=48,
    )
    hit = next(c for c in chunks if "TARGET_CHILD_ANSWER_XYZ" in c.index_text)
    offsets = compute_token_offsets(tok, doc)
    ps, pe, pts, pte = map_child_to_parent_1024(doc, offsets, hit.tok_start, hit.tok_end, parent_tokens=1024)
    assert ps <= hit.char_start and hit.char_end <= pe
    assert (pte - pts) <= 1024

    # 5 large parent windows must stay strictly <= 10000 including separators
    parent_inputs = [(0, 4500, 1200, 2300) for _ in range(5)]
    bounded = allocate_bounded_parent_spans(parent_inputs, max_total_chars=10000, sep_len=1, initial_per_doc_cap=2000)
    total = sum(e - s for s, e in bounded) + 4
    assert total <= 10000
    for (s, e), (ps, pe, cs, ce) in zip(bounded, parent_inputs, strict=True):
        assert ps <= s <= cs and ce <= e <= pe


def test_last_token_pooling_handles_left_and_right_padding() -> None:
    import torch
    from eval.public_rag.phase04_encoders import last_token_pool

    # Left-padded batch of 2, seq_len=4, dim=2
    hidden_left = torch.tensor([
        [[0.0, 0.0], [1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
        [[0.0, 0.0], [0.0, 0.0], [7.0, 8.0], [9.0, 10.0]],
    ])
    mask_left = torch.tensor([[0, 1, 1, 1], [0, 0, 1, 1]])
    pooled_left = last_token_pool(hidden_left, mask_left)
    assert torch.allclose(pooled_left, torch.tensor([[5.0, 6.0], [9.0, 10.0]]))

    # Right-padded batch of 2, seq_len=4, dim=2
    hidden_right = torch.tensor([
        [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [0.0, 0.0]],
        [[7.0, 8.0], [9.0, 10.0], [0.0, 0.0], [0.0, 0.0]],
    ])
    mask_right = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]])
    pooled_right = last_token_pool(hidden_right, mask_right)
    assert torch.allclose(pooled_right, torch.tensor([[5.0, 6.0], [9.0, 10.0]]))


def test_phase04_cache_key_covers_corpus_model_chunking_and_inference() -> None:
    from eval.public_rag.common import build_embedding_cache_key, compute_corpus_sha256
    from eval.public_rag.phase04_encoders import BGE_SMALL_SPEC, ModelSpec

    c_sha = compute_corpus_sha256(["d1::c0"], ["hello world"])
    inf1 = BGE_SMALL_SPEC.to_inference_config()
    inf2 = ModelSpec(
        key="bge_small",
        hf_repo=BGE_SMALL_SPEC.hf_repo,
        revision=BGE_SMALL_SPEC.revision,
        local_dir=BGE_SMALL_SPEC.local_dir,
        pooling="cls",
        query_prefix="Represent: ",
        max_length=512,
        default_batch_size=128,
    ).to_inference_config()

    k1 = build_embedding_cache_key(
        corpus_sha256=c_sha,
        model_sha256="m1",
        preprocessing_config={"strategy": "B_tok256_ov48", "inference": inf1},
    )
    k2 = build_embedding_cache_key(
        corpus_sha256=c_sha,
        model_sha256="m1",
        preprocessing_config={"strategy": "B_tok256_ov48", "inference": inf2},
    )
    k3 = build_embedding_cache_key(
        corpus_sha256=c_sha,
        model_sha256="m1",
        preprocessing_config={"strategy": "C_tok384_ov64", "inference": inf1},
    )
    assert len({k1, k2, k3}) == 3
