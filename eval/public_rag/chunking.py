#!/usr/bin/env python3
"""Deterministic document chunking, parent-doc deduplication, and post-hoc answer containment."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class ChunkRecord:
    chunk_id: str
    parent_doc_id: str
    text: str
    char_start: int
    char_end: int
    strategy: str


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def context_contains_answer(context_passages: list[str], reference_answer: str) -> bool:
    """Post-hoc check: does the actual context passed to the extractor contain the normalized reference answer?

    NOTE: This is strictly a post-hoc evidence containment metric, NOT semantic answer correctness.
    """
    ans_norm = normalize_text(reference_answer)
    if not ans_norm:
        return False
    combined = normalize_text("\n".join(context_passages))
    return ans_norm in combined


def chunk_truncated_2400(doc_id: str, text: str, max_chars: int = 2400) -> list[ChunkRecord]:
    end = min(len(text), max_chars)
    return [
        ChunkRecord(
            chunk_id=f"{doc_id}::c0",
            parent_doc_id=doc_id,
            text=text[:end],
            char_start=0,
            char_end=end,
            strategy="truncated_2400",
        )
    ]


def chunk_fixed_window(
    doc_id: str,
    text: str,
    window_chars: int = 2000,
    overlap_chars: int = 300,
    max_chunks: int = 12,
) -> list[ChunkRecord]:
    n = len(text)
    if n <= window_chars:
        return [
            ChunkRecord(
                chunk_id=f"{doc_id}::c0",
                parent_doc_id=doc_id,
                text=text,
                char_start=0,
                char_end=n,
                strategy="fixed_window",
            )
        ]
    step = max(1, window_chars - overlap_chars)
    chunks: list[ChunkRecord] = []
    start = 0
    idx = 0
    while start < n and len(chunks) < max_chunks:
        end = min(n, start + window_chars)
        chunks.append(
            ChunkRecord(
                chunk_id=f"{doc_id}::c{idx}",
                parent_doc_id=doc_id,
                text=text[start:end],
                char_start=start,
                char_end=end,
                strategy="fixed_window",
            )
        )
        if end >= n:
            break
        start += step
        idx += 1
    return chunks


def chunk_title_paragraph(
    doc_id: str,
    text: str,
    max_chars: int = 2000,
    max_chunks: int = 12,
) -> list[ChunkRecord]:
    lines = text.splitlines()
    title = ""
    if lines and lines[0].lower().startswith("title:"):
        title = lines[0].strip()[:240]

    paras: list[tuple[int, int, str]] = []
    for m in re.finditer(r"[^\n]+(?:\n[^\n]+)*", text):
        p_txt = m.group(0).strip()
        if p_txt:
            paras.append((m.start(), m.end(), p_txt))
    if not paras:
        end = min(len(text), max_chars)
        return [
            ChunkRecord(
                chunk_id=f"{doc_id}::c0",
                parent_doc_id=doc_id,
                text=text[:end],
                char_start=0,
                char_end=end,
                strategy="title_paragraph",
            )
        ]

    chunks: list[ChunkRecord] = []
    cur_start, cur_end = paras[0][0], paras[0][1]
    cur_parts = [paras[0][2]]
    cur_len = len(paras[0][2])
    prefix_budget = len(title) + 1 if title else 0

    def flush(c_idx: int, s: int, e: int, parts: list[str]) -> ChunkRecord:
        body = "\n\n".join(parts)
        if title and not body.startswith(title):
            combined = f"{title}\n{body}"
        else:
            combined = body
        return ChunkRecord(
            chunk_id=f"{doc_id}::c{c_idx}",
            parent_doc_id=doc_id,
            text=combined[:max_chars],
            char_start=s,
            char_end=min(e, s + max_chars),
            strategy="title_paragraph",
        )

    for p_start, p_end, p_txt in paras[1:]:
        if cur_len + 2 + len(p_txt) + prefix_budget <= max_chars:
            cur_parts.append(p_txt)
            cur_end = p_end
            cur_len += 2 + len(p_txt)
        else:
            chunks.append(flush(len(chunks), cur_start, cur_end, cur_parts))
            if len(chunks) >= max_chunks:
                break
            cur_start, cur_end, cur_parts, cur_len = p_start, p_end, [p_txt], len(p_txt)

    if len(chunks) < max_chunks and cur_parts:
        chunks.append(flush(len(chunks), cur_start, cur_end, cur_parts))
    return chunks


def build_chunks_for_corpus(
    doc_map: dict[str, str],
    strategy: str,
    window_chars: int = 2000,
    overlap_chars: int = 300,
    max_chunks: int = 12,
) -> list[ChunkRecord]:
    chunks: list[ChunkRecord] = []
    for doc_id in sorted(doc_map.keys()):
        txt = doc_map[doc_id]
        if strategy == "truncated_2400":
            chunks.extend(chunk_truncated_2400(doc_id, txt, max_chars=2400))
        elif strategy == "fixed_window":
            chunks.extend(
                chunk_fixed_window(
                    doc_id, txt, window_chars=window_chars, overlap_chars=overlap_chars, max_chunks=max_chunks
                )
            )
        elif strategy == "title_paragraph":
            chunks.extend(
                chunk_title_paragraph(doc_id, txt, max_chars=window_chars, max_chunks=max_chunks)
            )
        else:
            raise ValueError(f"Unknown chunking strategy: {strategy}")
    return chunks


def dedup_by_parent_doc(
    ranked_chunks: list[tuple[str, float]],
    chunk_lookup: dict[str, ChunkRecord],
    top_k_docs: int = 10,
) -> list[dict[str, Any]]:
    """Deduplicate ranked chunks by parent_doc_id, keeping each parent's highest-ranked chunk."""
    seen_parents: set[str] = set()
    out: list[dict[str, Any]] = []
    for cid, score in ranked_chunks:
        rec = chunk_lookup[cid]
        if rec.parent_doc_id in seen_parents:
            continue
        seen_parents.add(rec.parent_doc_id)
        out.append({
            "parent_doc_id": rec.parent_doc_id,
            "chunk_id": rec.chunk_id,
            "char_start": rec.char_start,
            "char_end": rec.char_end,
            "score": float(score),
        })
        if len(out) >= top_k_docs:
            break
    return out
