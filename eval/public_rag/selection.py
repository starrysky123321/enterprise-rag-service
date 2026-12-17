#!/usr/bin/env python3
"""Strictly isolated, deterministic evidence-span selection strategies for TechQA.

ISOLATION CONTRACT:
  This module ONLY accepts (question, candidates) where each CandidateDoc contains:
    - rank: 1-based retrieval rank (1..5)
    - text: full source document text
    - hit_start: winning chunk start char offset
    - hit_end: winning chunk end char offset
  It NEVER receives doc IDs, question IDs, answers, gold labels, split names, or answerability flags.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import asdict, dataclass
from time import perf_counter
from typing import Any

HIGH_CUE_RE = re.compile(
    r"^(resolving the problem|resolution|solution|workaround|answer|fix information|"
    r"fix is available|remediation|cause|root cause|problem conclusion|"
    r"diagnosing the problem|recommended|corrective action|circumvention)\b",
    re.I,
)
MED_CUE_RE = re.compile(
    r"^(problem summary|error description|problem description|symptom|"
    r"problem\s*\(abstract\)|summary|question|environment|steps to reproduce|"
    r"procedure|overview|apar information)\b",
    re.I,
)
LOW_CUE_RE = re.compile(
    r"^(apar status|\*\s*apar is sysrouted|this document applies only to|"
    r"related information|product alias/synonym|cross reference|document information|"
    r"historical number|copyright|getting assistance from ibm support)\b",
    re.I,
)

STOPWORDS = frozenset({
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being", "to", "of",
    "in", "on", "for", "with", "at", "by", "from", "as", "it", "this", "that", "and",
    "or", "not", "but", "if", "so", "do", "does", "did", "can", "could", "would",
    "should", "have", "has", "had", "what", "which", "who", "how", "when", "where",
    "why", "i", "we", "you", "they", "my", "our", "your", "their", "me", "us",
    "there", "using", "use", "used", "get", "getting", "need", "want", "please",
    "anyone", "know",
})
TOKEN_RE = re.compile(r"[a-z0-9_.\-]+")


@dataclass(frozen=True, slots=True)
class CandidateDoc:
    """Strictly label-free candidate document passed to selectors."""
    rank: int
    text: str
    hit_start: int
    hit_end: int


@dataclass(frozen=True, slots=True)
class DocUnit:
    """Contiguous, section-tagged document slice with exact character offsets."""
    char_start: int
    char_end: int
    section_header: str
    section_tier: int  # 2=high cue, 1=med cue, 0=neutral, -1=boilerplate


@dataclass(frozen=True, slots=True)
class SelectionConfig:
    """Frozen configuration for evidence selection and budget enforcement."""
    max_total_chars: int = 10000
    max_base_passage_chars: int = 2000
    span_sep: str = "\n"
    merge_gap: int = 8
    adjacent_step: int = 1700
    unit_max_chars: int = 1200
    unit_overlap_chars: int = 250
    min_unit_score: float = 0.45
    rank_weights: tuple[float, ...] = (1.5, 1.2, 0.9, 0.6, 0.4)
    rank_floors: tuple[int, ...] = (2000, 2000, 1800, 1400, 1200)
    fill_remaining_adjacent: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class SelectionResult:
    """Selected intervals, rendered context string, exact char count, and latency."""
    strategy: str
    doc_spans: list[list[tuple[int, int]]]
    rendered_context: str
    total_chars: int
    per_doc_chars: list[int]
    elapsed_ms: float


def tokenize_query(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall((text or "").lower()) if len(t) > 1 and t not in STOPWORDS]


def classify_major_header(line_stripped: str) -> tuple[str, int] | None:
    """Classify generic technical document section headers without per-question rules."""
    if not line_stripped or len(line_stripped) > 85:
        return None
    if HIGH_CUE_RE.match(line_stripped):
        return (line_stripped, 2)
    if MED_CUE_RE.match(line_stripped):
        return (line_stripped, 1)
    if LOW_CUE_RE.match(line_stripped):
        return (line_stripped, -1)
    if (
        line_stripped.isupper()
        and 4 <= len(line_stripped) <= 45
        and sum(ch.isalpha() for ch in line_stripped) >= 4
        and ":" not in line_stripped
        and "=" not in line_stripped
    ):
        return (line_stripped, 0)
    return None


def segment_document(
    text: str,
    max_unit_chars: int = 1200,
    overlap_chars: int = 250,
) -> list[DocUnit]:
    """Segment document into section-tagged units; slices oversize paragraphs without dropping tails."""
    if not text:
        return []
    lines: list[tuple[int, int, str]] = []
    pos = 0
    for ln in text.splitlines(keepends=True):
        lines.append((pos, pos + len(ln), ln))
        pos += len(ln)

    sections: list[tuple[int, int, str, int]] = []
    cur_sec = "intro"
    cur_tier = 0
    cur_s: int | None = None
    cur_e: int | None = None

    for s, e, ln in lines:
        st = ln.strip()
        if not st:
            continue
        hdr = classify_major_header(st)
        if hdr is not None:
            if cur_s is not None and cur_e is not None:
                sections.append((cur_s, cur_e, cur_sec, cur_tier))
            cur_sec, cur_tier = hdr
            cur_s, cur_e = s, e
        else:
            if cur_s is None:
                cur_s, cur_e = s, e
            else:
                cur_e = e
    if cur_s is not None and cur_e is not None:
        sections.append((cur_s, cur_e, cur_sec, cur_tier))

    units: list[DocUnit] = []
    for ss, se, sec, tier in sections:
        while se > ss and text[se - 1].isspace():
            se -= 1
        while ss < se and text[ss].isspace():
            ss += 1
        if ss >= se:
            continue
        if se - ss <= max_unit_chars:
            units.append(DocUnit(ss, se, sec, tier))
            continue

        sub = text[ss:se]
        p_starts = [0] + [m.end() for m in re.finditer(r"\n\s*\n", sub)]
        p_spans: list[tuple[int, int]] = []
        for idx, ps in enumerate(p_starts):
            pe = p_starts[idx + 1] if idx + 1 < len(p_starts) else len(sub)
            a, b = ss + ps, ss + pe
            while b > a and text[b - 1].isspace():
                b -= 1
            while a < b and text[a].isspace():
                a += 1
            if a < b:
                p_spans.append((a, b))

        cur_a: int | None = None
        cur_b: int | None = None
        for pa, pb in p_spans:
            if pb - pa > max_unit_chars:
                if cur_a is not None and cur_b is not None:
                    units.append(DocUnit(cur_a, cur_b, sec, tier))
                    cur_a = cur_b = None
                u_s = pa
                while u_s < pb:
                    u_e = min(pb, u_s + max_unit_chars)
                    if u_e < pb:
                        nl = text.rfind("\n", u_s + max_unit_chars // 2, u_e)
                        if nl > u_s:
                            u_e = nl
                    units.append(DocUnit(u_s, u_e, sec, tier))
                    if u_e >= pb:
                        break
                    u_s = max(u_s + 1, u_e - overlap_chars)
            else:
                if cur_a is None:
                    cur_a, cur_b = pa, pb
                elif pb - cur_a <= max_unit_chars:
                    cur_b = pb
                else:
                    if cur_b is not None:
                        units.append(DocUnit(cur_a, cur_b, sec, tier))
                    cur_a, cur_b = pa, pb
        if cur_a is not None and cur_b is not None:
            units.append(DocUnit(cur_a, cur_b, sec, tier))
    return units


def merge_intervals(intervals: list[tuple[int, int]], merge_gap: int = 8) -> list[tuple[int, int]]:
    """Sort, deduplicate, and merge overlapping or near-adjacent character intervals."""
    if not intervals:
        return []
    iv = sorted((s, e) for s, e in intervals if s < e)
    if not iv:
        return []
    out = [iv[0]]
    for s, e in iv[1:]:
        ps, pe = out[-1]
        if s <= pe + merge_gap:
            out[-1] = (ps, max(pe, e))
        else:
            out.append((s, e))
    return out


def rendered_length(doc_spans: list[list[tuple[int, int]]], sep: str = "\n") -> int:
    total_raw = sum(e - s for spans in doc_spans for s, e in spans)
    n_spans = sum(len(spans) for spans in doc_spans)
    return total_raw + (len(sep) * (n_spans - 1) if n_spans > 1 else 0)


def trim_spans_to_cap(
    doc_spans: list[list[tuple[int, int]]],
    max_total_chars: int,
    sep: str = "\n",
) -> list[list[tuple[int, int]]]:
    """Enforce strict total rendered length <= max_total_chars (including separators)."""
    spans = [list(s) for s in doc_spans]
    while rendered_length(spans, sep) > max_total_chars:
        excess = rendered_length(spans, sep) - max_total_chars
        trimmed = False
        for j in range(len(spans) - 1, -1, -1):
            if spans[j]:
                s, e = spans[j][-1]
                cut = min(excess, e - s)
                if cut > 0:
                    if e - cut > s:
                        spans[j][-1] = (s, e - cut)
                    else:
                        spans[j].pop()
                    trimmed = True
                    break
        if not trimmed:
            break
    return spans


def render_spans(
    candidates: list[CandidateDoc],
    doc_spans: list[list[tuple[int, int]]],
    sep: str = "\n",
) -> tuple[str, list[int]]:
    passages: list[str] = []
    per_doc_chars: list[int] = []
    for cand, spans in zip(candidates, doc_spans, strict=True):
        d_chars = 0
        for s, e in spans:
            seg = cand.text[s:e]
            passages.append(seg)
            d_chars += len(seg)
        per_doc_chars.append(d_chars)
    return sep.join(passages), per_doc_chars


def _baseline_spans(candidates: list[CandidateDoc], cfg: SelectionConfig) -> list[list[tuple[int, int]]]:
    out: list[list[tuple[int, int]]] = []
    for c in candidates:
        s = max(0, min(c.hit_start, len(c.text)))
        e = max(s, min(c.hit_end, s + cfg.max_base_passage_chars, len(c.text)))
        out.append([(s, e)] if e > s else [])
    return out


def _expand_adjacent_with_remaining(
    candidates: list[CandidateDoc],
    spans: list[list[tuple[int, int]]],
    cfg: SelectionConfig,
    step_limit: int | None,
) -> list[list[tuple[int, int]]]:
    rem = cfg.max_total_chars - rendered_length(spans, cfg.span_sep)
    if rem <= 0:
        return spans
    out = [list(x) for x in spans]
    for i, c in enumerate(candidates):
        if rem <= 0:
            break
        if not out[i]:
            continue
        s, e = out[i][0]
        dlen = len(c.text)
        cap_r = (dlen - e) if step_limit is None else min(step_limit, dlen - e)
        add_r = min(rem, max(0, cap_r))
        if add_r > 0:
            e += add_r
            rem -= add_r
        if rem > 0 and s > 0:
            cap_l = s if step_limit is None else min(step_limit, s)
            add_l = min(rem, max(0, cap_l))
            if add_l > 0:
                s -= add_l
                rem -= add_l
        out[i] = merge_intervals([(s, e)] + out[i][1:], merge_gap=cfg.merge_gap)
    return trim_spans_to_cap(out, cfg.max_total_chars, cfg.span_sep)


def _select_section_query(
    question: str,
    candidates: list[CandidateDoc],
    cfg: SelectionConfig,
) -> list[list[tuple[int, int]]]:
    q_toks = tokenize_query(question)
    q_set = set(q_toks)
    q_bigrams = set(zip(q_toks, q_toks[1:]))

    df: Counter[str] = Counter()
    for c in candidates:
        dt = set(tokenize_query(c.text))
        for t in q_set:
            if t in dt:
                df[t] += 1
    n_docs = max(1, len(candidates))
    idf = {t: math.log(1.0 + n_docs / (0.5 + df[t])) for t in q_set}
    idf_sum = max(1.0, sum(idf.values()))

    base_spans = _baseline_spans(candidates, cfg)
    extra_cands: list[tuple[float, int, int, int]] = []

    for i, c in enumerate(candidates):
        if not base_spans[i]:
            continue
        bs, be = base_spans[i][0]
        rank_w = cfg.rank_weights[i] if i < len(cfg.rank_weights) else cfg.rank_weights[-1]
        for u in segment_document(c.text, cfg.unit_max_chars, cfg.unit_overlap_chars):
            if u.char_start >= bs and u.char_end <= be:
                continue
            utxt = c.text[u.char_start : u.char_end]
            utoks = tokenize_query(utxt)
            uset = set(utoks)
            if not uset:
                continue
            overlap = q_set & uset
            rel = sum(idf[t] for t in overlap) / idf_sum
            tech_hits = sum(
                1 for t in overlap if any(ch.isdigit() for ch in t) or "-" in t or "_" in t
            )
            ubig = set(zip(utoks, utoks[1:]))
            big_rel = len(q_bigrams & ubig) / max(1, len(q_bigrams))
            sec_score = {2: 0.75, 1: 0.25, 0: 0.0, -1: -0.8}[u.section_tier]
            adj_bonus = (
                0.2
                if (u.char_start <= be + 20 and u.char_end >= bs)
                or (u.char_end >= bs - 20 and u.char_start <= be)
                else 0.0
            )
            if utxt.count("[/support/") > 1 or utxt.count("*") > 10:
                sec_score -= 0.5
            score = rank_w * (1.2 * rel + 0.5 * big_rel + 0.15 * tech_hits + sec_score + adj_bonus)
            if score >= cfg.min_unit_score:
                extra_cands.append((score, i, u.char_start, u.char_end))

    extra_cands.sort(key=lambda x: (-x[0], x[1], x[2]))
    spans = [list(x) for x in base_spans]

    for _, i, us, ue in extra_cands:
        cand_spans = [list(x) for x in spans]
        cand_spans[i] = merge_intervals(cand_spans[i] + [(us, ue)], merge_gap=cfg.merge_gap)
        new_len = rendered_length(cand_spans, cfg.span_sep)
        if new_len <= cfg.max_total_chars:
            spans = cand_spans
            continue

        need = new_len - cfg.max_total_chars
        reclaimable = 0
        for j in range(len(candidates) - 1, i, -1):
            floor_j = cfg.rank_floors[j] if j < len(cfg.rank_floors) else cfg.rank_floors[-1]
            if len(spans[j]) == 1:
                js, je = spans[j][0]
                if (je - js) > floor_j:
                    reclaimable += (je - js) - floor_j
        if reclaimable >= need:
            rem_need = need
            for j in range(len(candidates) - 1, i, -1):
                if rem_need <= 0:
                    break
                floor_j = cfg.rank_floors[j] if j < len(cfg.rank_floors) else cfg.rank_floors[-1]
                if len(spans[j]) == 1:
                    js, je = spans[j][0]
                    avail = (je - js) - floor_j
                    if avail > 0:
                        take = min(avail, rem_need)
                        spans[j][0] = (js, je - take)
                        rem_need -= take
            spans[i] = cand_spans[i]

    if cfg.fill_remaining_adjacent:
        spans = _expand_adjacent_with_remaining(candidates, spans, cfg, step_limit=None)
    return trim_spans_to_cap(spans, cfg.max_total_chars, cfg.span_sep)


def _select_head_fill_preserve_base(
    candidates: list[CandidateDoc],
    cap: int,
    cfg: SelectionConfig,
) -> list[list[tuple[int, int]]]:
    spans = trim_spans_to_cap(_baseline_spans(candidates, cfg), cap, cfg.span_sep)
    rem = cap - rendered_length(spans, cfg.span_sep)
    sep_len = len(cfg.span_sep)
    for i, c in enumerate(candidates):
        if rem <= 0 or not spans[i]:
            break
        dlen = len(c.text)
        s, e = spans[i][0]
        if s > 0:
            add = min(rem, s)
            if add == s:
                spans[i] = merge_intervals([(0, e)] + spans[i][1:], merge_gap=cfg.merge_gap)
                rem = cap - rendered_length(spans, cfg.span_sep)
            elif rem > sep_len:
                spans[i] = merge_intervals([(0, add - sep_len), (s, e)] + spans[i][1:], merge_gap=cfg.merge_gap)
                rem = cap - rendered_length(spans, cfg.span_sep)
        if rem > 0 and spans[i]:
            last_s, last_e = spans[i][-1]
            add_r = min(rem, max(0, dlen - last_e))
            if add_r > 0:
                spans[i][-1] = (last_s, last_e + add_r)
                spans[i] = merge_intervals(spans[i], merge_gap=cfg.merge_gap)
                rem = cap - rendered_length(spans, cfg.span_sep)
    return trim_spans_to_cap(spans, cap, cfg.span_sep)


def _select_head_fill_greedy(
    candidates: list[CandidateDoc],
    cap: int,
    cfg: SelectionConfig,
) -> list[list[tuple[int, int]]]:
    spans: list[list[tuple[int, int]]] = []
    rem = cap
    sep_len = len(cfg.span_sep)
    for c in candidates:
        if rem <= 0:
            spans.append([])
            continue
        sep_cost = sep_len if any(spans) else 0
        take = min(len(c.text), max(0, rem - sep_cost))
        if take > 0:
            spans.append([(0, take)])
            rem -= (take + sep_cost)
        else:
            spans.append([])
    return trim_spans_to_cap(spans, cap, cfg.span_sep)


def select_context(
    question: str,
    candidates: list[CandidateDoc],
    strategy: str,
    config: SelectionConfig | None = None,
    *,
    matched_per_doc_budgets: list[int] | None = None,
    matched_total_cap: int | None = None,
) -> SelectionResult:
    """Execute one strictly isolated context-selection strategy."""
    cfg = config or SelectionConfig()
    t0 = perf_counter()

    if strategy == "baseline_raw":
        doc_spans = _baseline_spans(candidates, cfg)
    elif strategy == "baseline_single_chunk":
        doc_spans = trim_spans_to_cap(_baseline_spans(candidates, cfg), cfg.max_total_chars, cfg.span_sep)
    elif strategy == "adjacent_expand":
        base = trim_spans_to_cap(_baseline_spans(candidates, cfg), cfg.max_total_chars, cfg.span_sep)
        doc_spans = _expand_adjacent_with_remaining(candidates, base, cfg, step_limit=cfg.adjacent_step)
    elif strategy == "section_query_select":
        doc_spans = _select_section_query(question, candidates, cfg)
    elif strategy == "head_fill_equal_budget":
        doc_spans = _select_head_fill_preserve_base(candidates, cfg.max_total_chars, cfg)
    elif strategy == "head_fill_greedy_10k":
        doc_spans = _select_head_fill_greedy(candidates, cfg.max_total_chars, cfg)
    elif strategy == "head_fill_matched_per_doc":
        if matched_per_doc_budgets is None:
            raise ValueError("matched_per_doc_budgets is required for head_fill_matched_per_doc")
        cap = matched_total_cap if matched_total_cap is not None else cfg.max_total_chars
        raw_spans = [
            [(0, min(len(c.text), max(0, b)))] if min(len(c.text), max(0, b)) > 0 else []
            for c, b in zip(candidates, matched_per_doc_budgets, strict=True)
        ]
        doc_spans = trim_spans_to_cap(raw_spans, cap, cfg.span_sep)
    elif strategy == "head_fill_matched_total":
        cap = matched_total_cap if matched_total_cap is not None else cfg.max_total_chars
        doc_spans = _select_head_fill_preserve_base(candidates, cap, cfg)
    else:
        raise ValueError(f"Unknown selection strategy: {strategy}")

    rendered, per_doc_chars = render_spans(candidates, doc_spans, cfg.span_sep)
    elapsed_ms = (perf_counter() - t0) * 1000.0
    if strategy != "baseline_raw":
        cap_check = matched_total_cap if (strategy.startswith("head_fill_matched") and matched_total_cap is not None) else cfg.max_total_chars
        assert len(rendered) <= cap_check, f"Budget exceeded: {len(rendered)} > {cap_check}"

    return SelectionResult(
        strategy=strategy,
        doc_spans=doc_spans,
        rendered_context=rendered,
        total_chars=len(rendered),
        per_doc_chars=per_doc_chars,
        elapsed_ms=elapsed_ms,
    )


def selection_module_sha256() -> str:
    """Return SHA256 hex digest of this selection implementation file for frozen replay audit."""
    from pathlib import Path
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def selection_config_sha256(config: SelectionConfig) -> str:
    raw = json.dumps(config.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()
