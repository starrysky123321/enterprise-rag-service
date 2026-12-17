#!/usr/bin/env python3
"""Independent verification, duplicate-sensitivity check, and forensic audit for Antigravity-Selection-results."""
from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.public_rag.chunking import build_chunks_for_corpus, normalize_text
from eval.public_rag.selection import SelectionConfig, selection_config_sha256, selection_module_sha256

DATA_DIR = Path("/usr/agent/Antigravity-PublicRAG-data/techqa")
EVIDENCE_DIR = Path("/usr/agent/Antigravity-Evidence-results")
RESULTS_DIR = Path("/usr/agent/Antigravity-Selection-results")

STRATEGIES = (
    "baseline_raw",
    "baseline_single_chunk",
    "adjacent_expand",
    "section_query_select",
    "head_fill_equal_budget",
    "head_fill_greedy_10k",
    "head_fill_matched_per_doc",
    "head_fill_matched_total",
)


def find_raw_answer_span(doc_text: str, ref_answer: str) -> tuple[int, int] | None:
    """Locate normalized reference answer inside raw doc_text, returning raw (start, end) offsets."""
    toks = normalize_text(ref_answer).split()
    if not toks:
        return None
    # Fast exact substring first (case-insensitive)
    pat_str = r"\s+".join(re.escape(t) for t in toks)
    m = re.search(pat_str, doc_text, re.I)
    if m:
        return (m.start(), m.end())
    # Fallback: map normalized index back to raw doc_text positions
    norm_chars: list[str] = []
    raw_idx_map: list[int] = []
    in_ws = True
    stripped = doc_text.strip()
    lead_offset = len(doc_text) - len(doc_text.lstrip())
    for i, ch in enumerate(stripped):
        if ch.isspace():
            if not in_ws:
                norm_chars.append(" ")
                raw_idx_map.append(lead_offset + i)
                in_ws = True
        else:
            norm_chars.append(ch.lower())
            raw_idx_map.append(lead_offset + i)
            in_ws = False
    norm_str = "".join(norm_chars).rstrip()
    ans_norm = " ".join(toks)
    pos = norm_str.find(ans_norm)
    if pos < 0:
        return None
    raw_s = raw_idx_map[pos]
    end_norm_idx = min(len(raw_idx_map) - 1, pos + len(ans_norm) - 1)
    raw_e = raw_idx_map[end_norm_idx] + 1
    return (raw_s, raw_e)


def verify_all_outputs(
    train_records: dict[str, dict[str, Any]],
    doc_map: dict[str, str],
) -> dict[str, Any]:
    frozen = json.loads((RESULTS_DIR / "frozen_selection_config.json").read_text(encoding="utf-8"))
    cfg = SelectionConfig()
    assert frozen["selection_module_sha256"] == selection_module_sha256()
    assert frozen["config_sha256"] == selection_config_sha256(cfg)

    checked_files = 0
    checked_rows = 0

    for split in ("dev", "eval"):
        ev_rows = {
            r["id"]: r
            for r in json.loads((EVIDENCE_DIR / f"cases_fixed_window_{split}_hybrid_rrf.json").read_text(encoding="utf-8"))
        }
        summary = json.loads((RESULTS_DIR / f"summary_selection_{split}.json").read_text(encoding="utf-8"))
        assert summary["selection_module_sha256"] == frozen["selection_module_sha256"]
        assert summary["config_sha256"] == frozen["config_sha256"]

        sec_rows_map: dict[str, dict[str, Any]] | None = None
        for strat in STRATEGIES:
            rows = json.loads((RESULTS_DIR / f"cases_selection_{split}_{strat}.json").read_text(encoding="utf-8"))
            if strat == "section_query_select":
                sec_rows_map = {r["id"]: r for r in rows}

            assert len(rows) == len(ev_rows)
            gs_cnt = 0
            any_cnt = 0
            jc_cnt = 0
            a2k_gs = 0
            top5_gs = 0
            refs_n = 0
            a2k_n = 0
            top5_n = 0

            for r in rows:
                qid = r["id"]
                ev = ev_rows[qid]
                assert r["top5_doc_ids"] == [p["parent_doc_id"] for p in ev["top5_context_offsets"]]
                assert r["top5_doc_ids"] == ev["top10_doc_ids"][: len(r["top5_doc_ids"])]

                passages: list[str] = []
                n_spans = 0
                gs_re = False
                any_re = False
                gold_docs = set(r["gold_doc_ids"])
                rec = train_records[qid]
                ref_norm = "" if (r["is_impossible"] or r["missing_reference_answer"]) else normalize_text(rec.get("answer") or "")

                for off in r["selected_offsets"]:
                    did = off["parent_doc_id"]
                    dtext = doc_map[did]
                    dlen = len(dtext)
                    prev_e = -1
                    d_chars = 0
                    for s, e in off["intervals"]:
                        assert 0 <= s < e <= dlen, (split, strat, qid, did, s, e, dlen)
                        assert s > prev_e, f"Unsorted/overlapping interval in {qid}/{did}: {off['intervals']}"
                        prev_e = e
                        seg = dtext[s:e]
                        passages.append(seg)
                        d_chars += len(seg)
                        n_spans += 1
                        if ref_norm and (ref_norm in normalize_text(seg)):
                            any_re = True
                            if did in gold_docs:
                                gs_re = True
                    assert d_chars == off["doc_chars"]

                rendered = "\n".join(passages)
                assert len(rendered) == r["actual_chars"]
                assert n_spans == r["num_spans"]
                if strat != "baseline_raw":
                    assert r["actual_chars"] <= 10000, (split, strat, qid, r["actual_chars"])
                if strat.startswith("head_fill_matched"):
                    assert sec_rows_map is not None
                    assert r["actual_chars"] <= sec_rows_map[qid]["actual_chars"]

                jc_re = bool(ref_norm and (ref_norm in normalize_text(rendered)))
                assert gs_re == r["gold_single_span_contains"]
                assert any_re == r["any_single_span_contains"]
                assert jc_re == r["joined_context_contains"]

                if ref_norm:
                    refs_n += 1
                    gs_cnt += int(gs_re)
                    any_cnt += int(any_re)
                    jc_cnt += int(jc_re)
                    if r["gold_in_top5"]:
                        top5_n += 1
                        top5_gs += int(gs_re)
                    if r["answer_only_after_2000"]:
                        a2k_n += 1
                        a2k_gs += int(gs_re)
                checked_rows += 1

            sm = summary["summaries"][strat]
            assert sm["overall_refs"]["n"] == refs_n
            assert sm["overall_refs"]["gold_single_span_n"] == gs_cnt
            assert sm["overall_refs"]["any_single_span_n"] == any_cnt
            assert sm["overall_refs"]["joined_context_n"] == jc_cnt
            assert sm["cond_gold_in_top5"]["n"] == top5_n
            assert sm["cond_gold_in_top5"]["gold_single_span_n"] == top5_gs
            assert sm["after_2000"]["n"] == a2k_n
            assert sm["after_2000"]["gold_single_span_n"] == a2k_gs
            checked_files += 1

    return {"verified_files": checked_files, "verified_rows": checked_rows}


def run_duplicate_sensitivity(train_records: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Exact audit_duplicates.py sensitivity analysis across all selection strategies."""
    q_norm = {qid: " ".join((r.get("question") or "").lower().split()) for qid, r in train_records.items()}
    groups: dict[str, list[tuple[str, str, bool]]] = defaultdict(list)
    for split in ("dev", "eval"):
        rows = json.loads((RESULTS_DIR / f"cases_selection_{split}_baseline_single_chunk.json").read_text(encoding="utf-8"))
        for r in rows:
            groups[q_norm[r["id"]]].append((split, r["id"], bool(r["is_impossible"])))

    conflicting = {k for k, v in groups.items() if len({x[2] for x in v}) > 1}
    keep_ids = {min(x[1] for x in v) for k, v in groups.items() if k not in conflicting}

    out: dict[str, Any] = {
        "total_distinct_normalized_questions": len(groups),
        "conflicting_label_groups": len(conflicting),
        "kept_unique_non_conflicting_qids": len(keep_ids),
        "splits": {},
    }
    for split in ("dev", "eval"):
        split_res: dict[str, Any] = {}
        for strat in STRATEGIES:
            rows = json.loads((RESULTS_DIR / f"cases_selection_{split}_{strat}.json").read_text(encoding="utf-8"))
            dedup_rows = [r for r in rows if r["id"] in keep_ids]

            def _stats(rs: list[dict[str, Any]]) -> dict[str, Any]:
                refs = [r for r in rs if (not r["is_impossible"]) and (not r["missing_reference_answer"])]
                a2k = [r for r in refs if r["answer_only_after_2000"]]
                top5 = [r for r in refs if r["gold_in_top5"]]
                gs = sum(1 for r in refs if r["gold_single_span_contains"])
                a2k_gs = sum(1 for r in a2k if r["gold_single_span_contains"])
                t5_gs = sum(1 for r in top5 if r["gold_single_span_contains"])
                return {
                    "total_n": len(rs),
                    "refs_n": len(refs),
                    "gold_single_n": gs,
                    "gold_single_rate": round(gs / max(1, len(refs)), 4),
                    "cond_top5_n": len(top5),
                    "cond_top5_gold_single_n": t5_gs,
                    "cond_top5_rate": round(t5_gs / max(1, len(top5)), 4),
                    "a2k_n": len(a2k),
                    "a2k_gold_single_n": a2k_gs,
                    "a2k_rate": round(a2k_gs / max(1, len(a2k)), 4),
                }

            split_res[strat] = {"full": _stats(rows), "dedup_non_conflicting": _stats(dedup_rows)}
        out["splits"][split] = split_res
    return out


def analyze_eval_108_and_43(
    train_records: dict[str, dict[str, Any]],
    doc_map: dict[str, str],
) -> dict[str, Any]:
    """Forensic audit of the 108 eval after_2000 cases and 43 fixed_window top5 misses using raw positions."""
    ev_fw = {
        r["id"]: r
        for r in json.loads((EVIDENCE_DIR / "cases_fixed_window_eval_hybrid_rrf.json").read_text(encoding="utf-8"))
    }
    sel_by_strat = {
        s: {r["id"]: r for r in json.loads((RESULTS_DIR / f"cases_selection_eval_{s}.json").read_text(encoding="utf-8"))}
        for s in STRATEGIES
    }

    a2k_rows = [r for r in ev_fw.values() if (not r["is_impossible"]) and r["answer_only_after_2000"]]
    assert len(a2k_rows) == 108

    raw_cats = Counter()
    miss_43_chunks = Counter()
    miss_43_recoverability = Counter()
    miss_43_non_c0_details: list[dict[str, Any]] = []
    miss_43_no_intact_details: list[dict[str, Any]] = []
    boundary_cross_examples: list[dict[str, Any]] = []
    late_start_examples: list[dict[str, Any]] = []
    rescued_by_sec_examples: list[dict[str, Any]] = []
    failed_in_sec_top5_examples: list[dict[str, Any]] = []

    for r in a2k_rows:
        qid = r["id"]
        gold, = r["gold_doc_ids"]
        dtext = doc_map[gold]
        ref = train_records[qid]["answer"]
        ref_n = normalize_text(ref)
        raw_span = find_raw_answer_span(dtext, ref)
        assert raw_span is not None, f"Could not locate raw answer for {qid} in {gold}"
        raw_s, raw_e = raw_span

        is_crossing = raw_s < 2000
        if is_crossing:
            raw_cats["raw_crosses_2000_boundary (raw_start < 2000 <= raw_end)"] += 1
            if len(boundary_cross_examples) < 5:
                boundary_cross_examples.append({"id": qid, "gold": gold, "raw_start": raw_s, "raw_end": raw_e})
        else:
            raw_cats["raw_starts_at_or_after_2000 (raw_start >= 2000)"] += 1
            if len(late_start_examples) < 5:
                late_start_examples.append({"id": qid, "gold": gold, "raw_start": raw_s, "raw_end": raw_e})

        # Also cross-check normalized prefix criterion from audit_context.py
        norm_cross = normalize_text(dtext).find(ref_n) < len(normalize_text(dtext[:2000]))
        raw_cats[f"norm_prefix_crosses_2000={norm_cross}"] += 1

        in_top5 = gold in r["top10_doc_ids"][:5]
        raw_cats[f"in_top5={in_top5}"] += 1

        if in_top5 and not r["context_contains_norm_answer"]:
            rk_idx = r["top10_doc_ids"].index(gold)
            win_off = r["top5_context_offsets"][rk_idx]
            cid_suffix = win_off["chunk_id"].split("::")[-1]
            miss_43_chunks[cid_suffix] += 1

            gold_chunks = build_chunks_for_corpus({gold: dtext}, "fixed_window")
            intact_chunks = [c.chunk_id.split("::")[-1] for c in gold_chunks if ref_n in normalize_text(c.text[:2000])]
            if intact_chunks:
                miss_43_recoverability["other_fixed_window_chunk_has_intact_answer"] += 1
                reason = "other_chunk"
            else:
                miss_43_recoverability["no_single_fixed_window_chunk_has_intact_answer"] += 1
                if raw_e > gold_chunks[-1].char_end:
                    reason = "beyond_max_chunks_12"
                elif (raw_e - raw_s) > 2000:
                    reason = "answer_longer_than_2000"
                else:
                    reason = "spans_300char_overlap_boundary"
                miss_43_recoverability[f"no_intact_{reason}"] += 1
                miss_43_no_intact_details.append({
                    "id": qid,
                    "gold": gold,
                    "raw_span": [raw_s, raw_e],
                    "doc_len": len(dtext),
                    "max_chunk_end": gold_chunks[-1].char_end,
                    "reason": reason,
                    "sec_rescued": sel_by_strat["section_query_select"][qid]["gold_single_span_contains"],
                })

            if cid_suffix != "c0":
                miss_43_non_c0_details.append({
                    "id": qid,
                    "gold": gold,
                    "rank": rk_idx + 1,
                    "winning_chunk": cid_suffix,
                    "win_span": [win_off["char_start"], win_off["char_end"]],
                    "raw_ans_span": [raw_s, raw_e],
                    "intact_chunks": intact_chunks,
                    "sec_rescued": sel_by_strat["section_query_select"][qid]["gold_single_span_contains"],
                })

        # Track rescued vs remaining failures in section_query_select
        sec_r = sel_by_strat["section_query_select"][qid]
        base_r = sel_by_strat["baseline_single_chunk"][qid]
        if sec_r["gold_single_span_contains"] and not base_r["gold_single_span_contains"]:
            if len(rescued_by_sec_examples) < 8:
                rescued_by_sec_examples.append({
                    "id": qid,
                    "gold": gold,
                    "raw_span": [raw_s, raw_e],
                    "base_gold_intervals": next(o["intervals"] for o in base_r["selected_offsets"] if o["parent_doc_id"] == gold),
                    "sec_gold_intervals": next(o["intervals"] for o in sec_r["selected_offsets"] if o["parent_doc_id"] == gold),
                    "adj_also_covered": sel_by_strat["adjacent_expand"][qid]["gold_single_span_contains"],
                })
        elif in_top5 and not sec_r["gold_single_span_contains"]:
            if len(failed_in_sec_top5_examples) < 8:
                failed_in_sec_top5_examples.append({
                    "id": qid,
                    "gold": gold,
                    "rank": r["top10_doc_ids"].index(gold) + 1,
                    "doc_len": len(dtext),
                    "raw_span": [raw_s, raw_e],
                    "sec_gold_intervals": next(o["intervals"] for o in sec_r["selected_offsets"] if o["parent_doc_id"] == gold),
                    "greedy_covered": sel_by_strat["head_fill_greedy_10k"][qid]["gold_single_span_contains"],
                })

    return {
        "total_a2k": len(a2k_rows),
        "raw_position_breakdown": dict(raw_cats),
        "boundary_cross_examples": boundary_cross_examples,
        "late_start_examples": late_start_examples,
        "miss_43_count": sum(miss_43_chunks.values()),
        "miss_43_winning_chunk_hist": dict(miss_43_chunks),
        "miss_43_recoverability_hist": dict(miss_43_recoverability),
        "miss_43_non_c0_details": miss_43_non_c0_details,
        "miss_43_no_intact_details": miss_43_no_intact_details,
        "rescued_by_sec_examples": rescued_by_sec_examples,
        "failed_in_sec_top5_examples": failed_in_sec_top5_examples,
    }


def main() -> None:
    train_records = {r["id"]: r for r in json.loads((DATA_DIR / "train.json").read_text(encoding="utf-8"))}
    corpus_dir = DATA_DIR / "corpus" / "corpus"
    doc_map = {p.name: p.read_text(encoding="utf-8", errors="replace").strip() for p in corpus_dir.rglob("*") if p.is_file()}

    v_res = verify_all_outputs(train_records, doc_map)
    dup_res = run_duplicate_sensitivity(train_records)
    f_res = analyze_eval_108_and_43(train_records, doc_map)

    out = {
        "verification": v_res,
        "duplicate_sensitivity": dup_res,
        "eval_108_and_43_forensics": f_res,
    }
    (RESULTS_DIR / "verified_selection_audit.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"VERIFIED OK: {v_res['verified_files']} files, {v_res['verified_rows']} per-case rows matched 100%!")
    print("108 raw breakdown:", json.dumps(f_res["raw_position_breakdown"], indent=2))
    print("43 winning chunks:", f_res["miss_43_winning_chunk_hist"])
    print("43 recoverability:", f_res["miss_43_recoverability_hist"])
    print("43 non-c0 cases:", json.dumps(f_res["miss_43_non_c0_details"], indent=2))
    print("43 no-intact cases:", json.dumps(f_res["miss_43_no_intact_details"], indent=2))
    print("\nDuplicate sensitivity (eval):")
    for s, d in dup_res["splits"]["eval"].items():
        fu, dd = d["full"], d["dedup_non_conflicting"]
        print(f"  {s:26s}: full={fu['gold_single_n']}/{fu['refs_n']} ({100*fu['gold_single_rate']:.2f}%) a2k={fu['a2k_gold_single_n']}/{fu['a2k_n']} -> dedup={dd['gold_single_n']}/{dd['refs_n']} ({100*dd['gold_single_rate']:.2f}%) a2k={dd['a2k_gold_single_n']}/{dd['a2k_n']}")


if __name__ == "__main__":
    main()
