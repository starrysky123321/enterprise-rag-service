#!/usr/bin/env python3
"""Phase 04 token-based chunking (B, C, E), char baseline wrapper (A), and 1024-token parent mapper (D)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from eval.public_rag.chunking import chunk_fixed_window


@dataclass(frozen=True, slots=True)
class Phase04Chunk:
    chunk_id: str
    parent_doc_id: str
    index_text: str
    char_start: int
    char_end: int
    tok_start: int
    tok_end: int
    strategy: str
    title_tokens: int = 0


def compute_token_offsets(tokenizer: Any, text: str) -> list[tuple[int, int]]:
    """Return exact (char_start, char_end) offsets in text for every non-empty token."""
    if not text:
        return []
    enc = tokenizer(
        text,
        add_special_tokens=False,
        truncation=False,
        return_offsets_mapping=True,
    )
    offsets = [(int(s), int(e)) for s, e in enc["offset_mapping"] if int(e) > int(s)]
    if not offsets:
        return [(0, len(text))]
    return offsets


def extract_title_with_budget(
    tokenizer: Any,
    text: str,
    max_title_tokens: int = 64,
    max_title_chars: int = 240,
) -> tuple[str, int, bool]:
    """Extract optional 'Title: ...' first line bounded by max_title_tokens."""
    lines = text.splitlines()
    if not lines or not lines[0].lower().startswith("title:"):
        return ("", 0, False)
    raw_title = lines[0].strip()[:max_title_chars]
    if not raw_title:
        return ("", 0, False)
    enc = tokenizer(
        raw_title,
        add_special_tokens=False,
        truncation=False,
        return_offsets_mapping=True,
    )
    offs = [(int(s), int(e)) for s, e in enc["offset_mapping"] if int(e) > int(s)]
    if len(offs) <= max_title_tokens:
        return (raw_title, len(offs), False)
    cut_end = offs[max_title_tokens - 1][1]
    return (raw_title[:cut_end].strip(), max_title_tokens, True)


def chunk_doc_tokens(
    doc_id: str,
    text: str,
    tokenizer: Any,
    *,
    strategy: str,
    window_tokens: int,
    overlap_tokens: int,
    with_title_enhancement: bool = False,
    max_title_tokens: int = 64,
) -> tuple[list[Phase04Chunk], dict[str, Any]]:
    """Slice doc_text into token windows via tokenizer offsets without dropping document tails."""
    offsets = compute_token_offsets(tokenizer, text)
    n_tok = len(offsets)
    if n_tok == 0:
        return ([], {"n_tokens": 0, "title_tokens": 0, "title_truncated": False})

    title_str = ""
    title_toks = 0
    title_trunc = False
    if with_title_enhancement:
        title_str, title_toks, title_trunc = extract_title_with_budget(
            tokenizer, text, max_title_tokens=max_title_tokens
        )

    step = max(1, window_tokens - overlap_tokens)
    chunks: list[Phase04Chunk] = []
    t_start = 0
    idx = 0
    while t_start < n_tok:
        t_end = min(n_tok, t_start + window_tokens)
        c_start = 0 if t_start == 0 else offsets[t_start][0]
        c_end = len(text) if t_end == n_tok else offsets[t_end - 1][1]
        source_slice = text[c_start:c_end]
        if with_title_enhancement and title_str and c_start > 0:
            index_txt = f"{title_str}\n{source_slice}"
            used_title_toks = title_toks
        else:
            index_txt = source_slice
            used_title_toks = 0
        chunks.append(
            Phase04Chunk(
                chunk_id=f"{doc_id}::c{idx}",
                parent_doc_id=doc_id,
                index_text=index_txt,
                char_start=c_start,
                char_end=c_end,
                tok_start=t_start,
                tok_end=t_end,
                strategy=strategy,
                title_tokens=used_title_toks,
            )
        )
        if t_end >= n_tok:
            break
        t_start += step
        idx += 1
    return chunks, {"n_tokens": n_tok, "title_tokens": title_toks, "title_truncated": title_trunc}


def map_child_to_parent_1024(
    text: str,
    offsets: list[tuple[int, int]],
    child_tok_start: int,
    child_tok_end: int,
    parent_tokens: int = 1024,
) -> tuple[int, int, int, int]:
    """Return (p_char_start, p_char_end, p_tok_start, p_tok_end) centered on winning child hit."""
    n_tok = len(offsets)
    if n_tok == 0:
        return (0, len(text), 0, 0)
    if n_tok <= parent_tokens:
        return (0, len(text), 0, n_tok)
    mid = (child_tok_start + child_tok_end) // 2
    p_tok_start = max(0, min(n_tok - parent_tokens, mid - (parent_tokens // 2)))
    p_tok_end = min(n_tok, p_tok_start + parent_tokens)
    p_char_start = 0 if p_tok_start == 0 else offsets[p_tok_start][0]
    p_char_end = len(text) if p_tok_end == n_tok else offsets[p_tok_end - 1][1]
    return (p_char_start, p_char_end, p_tok_start, p_tok_end)


def bound_parent_span_around_child(
    p_start: int,
    p_end: int,
    c_start: int,
    c_end: int,
    max_chars: int,
) -> tuple[int, int]:
    """Trim parent window [p_start, p_end) to <= max_chars while preserving child [c_start, c_end)."""
    if p_end - p_start <= max_chars:
        return (p_start, p_end)
    cs = max(p_start, c_start)
    ce = min(p_end, c_end)
    if ce <= cs:
        return (p_start, min(p_end, p_start + max_chars))
    if ce - cs >= max_chars:
        return (cs, cs + max_chars)
    extra = max_chars - (ce - cs)
    left_avail = cs - p_start
    right_avail = p_end - ce
    left_take = min(left_avail, extra // 2)
    right_take = min(right_avail, extra - left_take)
    leftover = extra - left_take - right_take
    if leftover > 0:
        if left_avail > left_take:
            add_l = min(leftover, left_avail - left_take)
            left_take += add_l
            leftover -= add_l
        if leftover > 0 and right_avail > right_take:
            add_r = min(leftover, right_avail - right_take)
            right_take += add_r
    return (cs - left_take, ce + right_take)


def allocate_bounded_parent_spans(
    parent_spans: list[tuple[int, int, int, int]],
    *,
    max_total_chars: int = 10000,
    sep_len: int = 1,
    initial_per_doc_cap: int = 2000,
) -> list[tuple[int, int]]:
    """Allocate bounded spans inside each 1024-token parent block under strict total_chars <= max_total_chars."""
    n = len(parent_spans)
    if n == 0:
        return []
    sep_total = sep_len * (n - 1)
    budget = max(0, max_total_chars - sep_total)
    # First pass: symmetric cap up to initial_per_doc_cap per doc
    per_doc_caps = [min(initial_per_doc_cap, budget // n if n else 0) for _ in range(n)]
    spans = [
        bound_parent_span_around_child(ps, pe, cs, ce, cap)
        for (ps, pe, cs, ce), cap in zip(parent_spans, per_doc_caps, strict=True)
    ]
    used = sum(e - s for s, e in spans)
    rem = budget - used
    # Second pass: distribute remaining budget in rank order within full parent window [ps, pe)
    if rem > 0:
        for i, (ps, pe, cs, ce) in enumerate(parent_spans):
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


def build_phase04_chunks(
    doc_map: dict[str, str],
    strategy: str,
    small_tokenizer: Any | None = None,
) -> tuple[list[Phase04Chunk], dict[str, Any]]:
    """Build chunks for A, B, C, or E across doc_map in deterministic sorted doc_id order."""
    chunks: list[Phase04Chunk] = []
    meta_stats: dict[str, Any] = {
        "strategy": strategy,
        "docs": len(doc_map),
        "title_docs": 0,
        "title_truncated_docs": 0,
        "max_doc_tokens": 0,
        "max_title_tokens": 0,
    }
    for doc_id in sorted(doc_map.keys()):
        txt = doc_map[doc_id]
        if strategy == "A_char2000_ov300":
            for fc in chunk_fixed_window(doc_id, txt, window_chars=2000, overlap_chars=300, max_chunks=12):
                chunks.append(
                    Phase04Chunk(
                        chunk_id=fc.chunk_id,
                        parent_doc_id=fc.parent_doc_id,
                        index_text=fc.text,
                        char_start=fc.char_start,
                        char_end=fc.char_end,
                        tok_start=0,
                        tok_end=0,
                        strategy=strategy,
                        title_tokens=0,
                    )
                )
        elif strategy in ("B_tok256_ov48", "C_tok384_ov64", "E_tok256_ov48_title"):
            assert small_tokenizer is not None
            w = 384 if strategy == "C_tok384_ov64" else 256
            ov = 64 if strategy == "C_tok384_ov64" else 48
            with_t = strategy == "E_tok256_ov48_title"
            d_chunks, d_meta = chunk_doc_tokens(
                doc_id,
                txt,
                small_tokenizer,
                strategy=strategy,
                window_tokens=w,
                overlap_tokens=ov,
                with_title_enhancement=with_t,
                max_title_tokens=64,
            )
            chunks.extend(d_chunks)
            meta_stats["max_doc_tokens"] = max(meta_stats["max_doc_tokens"], d_meta["n_tokens"])
            if d_meta["title_tokens"] > 0:
                meta_stats["title_docs"] += 1
                meta_stats["max_title_tokens"] = max(meta_stats["max_title_tokens"], d_meta["title_tokens"])
            if d_meta["title_truncated"]:
                meta_stats["title_truncated_docs"] += 1
        else:
            raise ValueError(f"Unknown chunking strategy: {strategy}")
    meta_stats["total_chunks"] = len(chunks)
    return chunks, meta_stats
