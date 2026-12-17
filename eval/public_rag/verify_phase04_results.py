#!/usr/bin/env python3
"""Independent verification & duplicate-sensitivity audit for Antigravity-Phase04-results."""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.public_rag.chunking import normalize_text

DATA_DIR = Path("/usr/agent/Antigravity-PublicRAG-data/techqa")
RESULTS_DIR = Path("/usr/agent/Antigravity-Phase04-results")


def paired_delta(base_rows: list[dict], targ_rows: list[dict], key: str, pred: Any) -> dict[str, Any]:
    bm = {r["id"]: r for r in base_rows if pred(r)}
    tm = {r["id"]: r for r in targ_rows if pred(r)}
    imp, reg = [], []
    for qid, br in bm.items():
        tr = tm[qid]
        bo = bool(br[key])
        to = bool(tr[key])
        if (not bo) and to:
            imp.append(qid)
        elif bo and (not to):
            reg.append(qid)
    return {
        "n": len(bm),
        "improved": len(imp),
        "regressed": len(reg),
        "net": len(imp) - len(reg),
        "imp_sample": imp[:8],
        "reg_sample": reg[:8],
    }


def verify_case_file(
    path: Path,
    train_records: dict[str, dict[str, Any]],
    doc_map: dict[str, str],
) -> dict[str, Any]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    refs_n = 0
    gs_n = 0
    raw_gs_n = 0
    a2k_n = 0
    a2k_gs_n = 0
    top5_n = 0
    top5_gs_n = 0
    ans_n = 0
    r5_sum = 0.0
    r10_sum = 0.0
    mrr_sum = 0.0

    for r in rows:
        qid = r["id"]
        rec = train_records[qid]
        is_imp = bool(r["is_impossible"])
        missing_ref = bool(r["missing_reference_answer"])
        gold_docs = set(r["gold_doc_ids"])
        ref_norm = "" if (is_imp or missing_ref) else normalize_text(rec.get("answer") or "")

        assert r["top5_doc_ids"] == r["top10_doc_ids"][: len(r["top5_doc_ids"])]

        def _recheck_offsets(offsets: list[dict[str, Any]], expected_chars: int) -> tuple[bool, bool, bool]:
            passages: list[str] = []
            gs_re = False
            as_re = False
            for o in offsets:
                did = o["parent_doc_id"]
                dtxt = doc_map[did]
                dlen = len(dtxt)
                prev_e = -1
                dchars = 0
                for s, e in o["intervals"]:
                    assert 0 <= s < e <= dlen, (path.name, qid, did, s, e, dlen)
                    assert s > prev_e, (path.name, qid, did, o["intervals"])
                    prev_e = e
                    seg = dtxt[s:e]
                    passages.append(seg)
                    dchars += len(seg)
                    if ref_norm and (ref_norm in normalize_text(seg)):
                        as_re = True
                        if did in gold_docs:
                            gs_re = True
                assert dchars == o["doc_chars"]
            rendered = "\n".join(passages)
            assert len(rendered) == expected_chars, (path.name, qid, len(rendered), expected_chars)
            assert len(rendered) <= 10000, (path.name, qid, len(rendered))
            jc_re = bool(ref_norm and (ref_norm in normalize_text(rendered)))
            return (gs_re, as_re, jc_re)

        gs_re, as_re, jc_re = _recheck_offsets(r["selected_offsets"], r["actual_chars"])
        r_gs_re, r_as_re, _ = _recheck_offsets(r["raw_offsets"], r["raw_actual_chars"])

        assert gs_re == r["gold_single_span_contains"]
        assert as_re == r["any_single_span_contains"]
        assert jc_re == r["joined_context_contains"]
        assert r_gs_re == r["raw_gold_single_span_contains"]
        assert r_as_re == r["raw_any_single_span_contains"]

        if not is_imp:
            ans_n += 1
            r5_sum += r["recall_at_5"]
            r10_sum += r["recall_at_10"]
            mrr_sum += r["mrr_at_10"]
            if not missing_ref:
                refs_n += 1
                gs_n += int(gs_re)
                raw_gs_n += int(r_gs_re)
                if r["gold_in_top5"]:
                    top5_n += 1
                    top5_gs_n += int(gs_re)
                if r["answer_only_after_2000"]:
                    a2k_n += 1
                    a2k_gs_n += int(gs_re)

    return {
        "rows": len(rows),
        "ans_n": ans_n,
        "refs_n": refs_n,
        "recall_at_5": round(r5_sum / max(1, ans_n), 4),
        "recall_at_10": round(r10_sum / max(1, ans_n), 4),
        "mrr_at_10": round(mrr_sum / max(1, ans_n), 4),
        "gold_single_span_n": gs_n,
        "gold_single_span_rate": round(gs_n / max(1, refs_n), 4),
        "raw_gold_single_span_n": raw_gs_n,
        "cond_top5_n": top5_n,
        "cond_top5_gs_n": top5_gs_n,
        "a2k_n": a2k_n,
        "a2k_gs_n": a2k_gs_n,
    }


def main() -> None:
    train_records = {r["id"]: r for r in json.loads((DATA_DIR / "train.json").read_text(encoding="utf-8"))}
    corpus_dir = DATA_DIR / "corpus" / "corpus"
    doc_map = {p.name: p.read_text(encoding="utf-8", errors="replace").strip() for p in corpus_dir.rglob("*") if p.is_file()}

    # Duplicate & conflicting question sensitivity (matching audit_duplicates.py)
    q_norm = {qid: " ".join((r.get("question") or "").lower().split()) for qid, r in train_records.items()}
    groups: dict[str, list[tuple[str, str, bool]]] = defaultdict(list)
    for r in train_records.values():
        groups[q_norm[r["id"]]].append(("all", r["id"], bool(r.get("is_impossible"))))
    conflicting = {k for k, v in groups.items() if len({x[2] for x in v}) > 1}
    keep_ids = {min(x[1] for x in v) for k, v in groups.items() if k not in conflicting}

    case_files = sorted(p for p in RESULTS_DIR.glob("cases_*.json") if not p.name.startswith("cases_dev_smoke_"))
    verified = {}
    dup_sens = {}
    eval_hybrid_rows: dict[str, list[dict[str, Any]]] = {}

    for p in case_files:
        stats = verify_case_file(p, train_records, doc_map)
        verified[p.name] = stats
        rows = json.loads(p.read_text(encoding="utf-8"))
        drows = [r for r in rows if r["id"] in keep_ids]
        d_refs = [r for r in drows if (not r["is_impossible"]) and (not r["missing_reference_answer"])]
        d_gs = sum(1 for r in d_refs if r["gold_single_span_contains"])
        d_a2k = [r for r in d_refs if r["answer_only_after_2000"]]
        d_a2k_gs = sum(1 for r in d_a2k if r["gold_single_span_contains"])
        dup_sens[p.name] = {
            "full_gs": f"{stats['gold_single_span_n']}/{stats['refs_n']}",
            "full_rate": stats["gold_single_span_rate"],
            "dedup_gs": f"{d_gs}/{len(d_refs)}",
            "dedup_rate": round(d_gs / max(1, len(d_refs)), 4),
            "dedup_a2k": f"{d_a2k_gs}/{len(d_a2k)}",
        }
        if p.name.startswith("cases_eval_") and p.name.endswith("_hybrid_rrf.json"):
            eval_hybrid_rows[p.name] = rows

    # Paired deltas on eval hybrid_rrf relative to A_char2000_ov300_bge_small
    paired_vs_a = {}
    base_name = "cases_eval_A_char2000_ov300_bge_small_hybrid_rrf.json"
    if base_name in eval_hybrid_rows:
        base_r = eval_hybrid_rows[base_name]
        for fname, rows in eval_hybrid_rows.items():
            if fname == base_name:
                continue
            paired_vs_a[fname] = {
                "overall_gold_single": paired_delta(
                    base_r, rows, "gold_single_span_contains", lambda r: (not r["is_impossible"]) and (not r["missing_reference_answer"])
                ),
                "after_2000_gold_single": paired_delta(
                    base_r, rows, "gold_single_span_contains", lambda r: (not r["is_impossible"]) and (not r["missing_reference_answer"]) and r["answer_only_after_2000"]
                ),
                "recall_at_5": paired_delta(
                    base_r, rows, "recall_at_5", lambda r: not r["is_impossible"]
                ),
            }

    out = {
        "verified_files_count": len(verified),
        "total_rows_verified": sum(v["rows"] for v in verified.values()),
        "verified_summary": verified,
        "duplicate_sensitivity": {
            "distinct_questions": len(groups),
            "conflicting_groups": len(conflicting),
            "kept_ids": len(keep_ids),
            "per_file": dup_sens,
        },
        "eval_hybrid_paired_vs_A": paired_vs_a,
    }
    (RESULTS_DIR / "verified_phase04_audit.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"VERIFIED OK: {out['verified_files_count']} files, {out['total_rows_verified']} rows 100%!")
    if paired_vs_a:
        print("Paired eval hybrid_rrf vs A:")
        for k, v in paired_vs_a.items():
            ov = v["overall_gold_single"]
            a2 = v["after_2000_gold_single"]
            r5 = v["recall_at_5"]
            print(f"  {k:62s} | gs={ov['net']:+d} (+{ov['improved']}/-{ov['regressed']}) | a2k={a2['net']:+d} | R@5={r5['net']:+d}")


if __name__ == "__main__":
    main()
