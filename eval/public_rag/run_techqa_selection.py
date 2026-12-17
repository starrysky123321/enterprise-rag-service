#!/usr/bin/env python3
"""TechQA Context Selection Benchmark (reusing fixed_window hybrid_rrf top-5 rankings).

Protocol:
  1. Strict isolation: selectors only receive (question, top-5 CandidateDoc(rank, text, hit_start, hit_end)).
  2. Dev-first freeze: running --split dev writes frozen_selection_config.json with implementation SHA256.
     Running --split eval verifies the frozen implementation & config SHA256 have not changed (one-shot replay).
  3. Baseline check: verifies exact baseline reproduction (eval: 245/486 joined, 7/108 after_2000).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.public_rag.chunking import normalize_text
from eval.public_rag.selection import (
    CandidateDoc,
    SelectionConfig,
    select_context,
    selection_config_sha256,
    selection_module_sha256,
)

DATA_DIR = Path("/usr/agent/Antigravity-PublicRAG-data/techqa")
EVIDENCE_DIR = Path("/usr/agent/Antigravity-Evidence-results")
RESULTS_DIR = Path("/usr/agent/Antigravity-Selection-results")
FROZEN_FILE = RESULTS_DIR / "frozen_selection_config.json"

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


def pct(values: list[float | int], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, math.ceil(p * len(s)) - 1))
    return round(float(s[idx]), 2)


def load_doc_map() -> dict[str, str]:
    corpus_dir = DATA_DIR / "corpus" / "corpus"
    if not corpus_dir.exists():
        corpus_dir = DATA_DIR / "corpus"
    files = sorted((p for p in corpus_dir.rglob("*") if p.is_file()), key=lambda p: p.name)
    return {p.name: p.read_text(encoding="utf-8", errors="replace").strip() for p in files}


def summarize_strategy(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ans = [r for r in rows if not r["is_impossible"]]
    refs = [r for r in ans if not r["missing_reference_answer"]]
    a2k = [r for r in refs if r["answer_only_after_2000"]]
    top5_hit_refs = [r for r in refs if r["gold_in_top5"]]
    unans = [r for r in rows if r["is_impossible"]]

    def _cov(sub: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(sub)
        if n == 0:
            return {"n": 0}
        gs = sum(1 for r in sub if r["gold_single_span_contains"])
        any_s = sum(1 for r in sub if r["any_single_span_contains"])
        jc = sum(1 for r in sub if r["joined_context_contains"])
        return {
            "n": n,
            "gold_single_span_n": gs,
            "gold_single_span_rate": round(gs / n, 4),
            "any_single_span_n": any_s,
            "any_single_span_rate": round(any_s / n, 4),
            "joined_context_n": jc,
            "joined_context_rate": round(jc / n, 4),
        }

    def _budget(sub: list[dict[str, Any]]) -> dict[str, Any]:
        chars = [r["actual_chars"] for r in sub]
        spans = [r["num_spans"] for r in sub]
        ms = [r["selection_ms"] for r in sub]
        per_rank_means = []
        for rk in range(5):
            vals = [
                r["selected_offsets"][rk]["doc_chars"]
                for r in sub
                if rk < len(r["selected_offsets"])
            ]
            per_rank_means.append(round(sum(vals) / max(1, len(vals)), 1))
        return {
            "n": len(sub),
            "chars_min": min(chars) if chars else 0,
            "chars_p50": pct(chars, 0.50),
            "chars_mean": round(sum(chars) / max(1, len(chars)), 1),
            "chars_p90": pct(chars, 0.90),
            "chars_p95": pct(chars, 0.95),
            "chars_max": max(chars) if chars else 0,
            "spans_mean": round(sum(spans) / max(1, len(spans)), 2),
            "per_rank_mean_chars": per_rank_means,
            "selection_ms_p50": pct(ms, 0.50),
            "selection_ms_p95": pct(ms, 0.95),
            "selection_ms_mean": round(sum(ms) / max(1, len(ms)), 3),
            "selection_ms_max": round(max(ms), 3) if ms else 0.0,
        }

    return {
        "total_n": len(rows),
        "answerable_n": len(ans),
        "answerable_with_ref_n": len(refs),
        "unanswerable_n": len(unans),
        "overall_refs": _cov(refs),
        "cond_gold_in_top5": _cov(top5_hit_refs),
        "after_2000": _cov(a2k),
        "budget_all": _budget(rows),
        "budget_answerable": _budget(ans),
        "budget_unanswerable": _budget(unans),
    }


def paired_delta(
    base_rows: list[dict[str, Any]],
    targ_rows: list[dict[str, Any]],
    metric_key: str,
    pred: Any,
) -> dict[str, Any]:
    bm = {r["id"]: r for r in base_rows if pred(r)}
    tm = {r["id"]: r for r in targ_rows if pred(r)}
    imp: list[str] = []
    reg: list[str] = []
    for qid, br in bm.items():
        tr = tm[qid]
        bo = bool(br[metric_key])
        to = bool(tr[metric_key])
        if (not bo) and to:
            imp.append(qid)
        elif bo and (not to):
            reg.append(qid)
    return {
        "n": len(bm),
        "improved": len(imp),
        "regressed": len(reg),
        "net_delta": len(imp) - len(reg),
        "improved_sample": imp[:10],
        "regressed_sample": reg[:10],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="TechQA Context Selection Benchmark")
    parser.add_argument("--split", required=True, choices=["dev", "eval"])
    parser.add_argument("--freeze-on-dev", action="store_true", help="Write frozen_selection_config.json after dev run")
    args = parser.parse_args()

    cfg = SelectionConfig()
    mod_sha = selection_module_sha256()
    cfg_sha = selection_config_sha256(cfg)

    if args.split == "eval":
        if not FROZEN_FILE.exists():
            raise FileNotFoundError(
                f"Must run --split dev --freeze-on-dev before one-shot eval replay! Missing {FROZEN_FILE}"
            )
        frozen = json.loads(FROZEN_FILE.read_text(encoding="utf-8"))
        if frozen["selection_module_sha256"] != mod_sha or frozen["config_sha256"] != cfg_sha:
            raise RuntimeError(
                f"Frozen implementation/config mismatch! Expected mod={frozen['selection_module_sha256']} "
                f"cfg={frozen['config_sha256']}, got mod={mod_sha} cfg={cfg_sha}"
            )
        print(f"[selection] Verified frozen hash for one-shot eval replay: mod={mod_sha[:12]} cfg={cfg_sha[:12]}", flush=True)

    train_records = {r["id"]: r for r in json.loads((DATA_DIR / "train.json").read_text(encoding="utf-8"))}
    evidence_rows = json.loads((EVIDENCE_DIR / f"cases_fixed_window_{args.split}_hybrid_rrf.json").read_text(encoding="utf-8"))
    doc_map = load_doc_map()
    print(f"[selection] Loaded split={args.split} queries={len(evidence_rows)} corpus_docs={len(doc_map)}", flush=True)

    all_rows_by_strat: dict[str, list[dict[str, Any]]] = {s: [] for s in STRATEGIES}

    for r in evidence_rows:
        qid = r["id"]
        rec = train_records[qid]
        question = (rec.get("question") or "").strip()
        is_imp = bool(r["is_impossible"])
        missing_ref = bool(r["missing_reference_answer"])
        after_2000 = bool(r["answer_only_after_2000"])
        gold_docs = set(r["gold_doc_ids"])
        ref_norm = "" if (is_imp or missing_ref) else normalize_text(rec.get("answer") or "")

        top5_offsets = r["top5_context_offsets"]
        top5_doc_ids = [p["parent_doc_id"] for p in top5_offsets]
        assert top5_doc_ids == r["top10_doc_ids"][: len(top5_doc_ids)]

        # Strictly isolated CandidateDoc list: NO qid, NO doc_id, NO answer, NO gold labels
        candidates = [
            CandidateDoc(
                rank=idx + 1,
                text=doc_map[p["parent_doc_id"]],
                hit_start=int(p["char_start"]),
                hit_end=int(p["char_end"]),
            )
            for idx, p in enumerate(top5_offsets)
        ]

        # Run non-matched strategies first, saving section_query_select result for matched controls
        sec_result = None
        for strat in STRATEGIES:
            if strat == "head_fill_matched_per_doc":
                assert sec_result is not None
                res = select_context(
                    question,
                    candidates,
                    strat,
                    cfg,
                    matched_per_doc_budgets=sec_result.per_doc_chars,
                    matched_total_cap=sec_result.total_chars,
                )
            elif strat == "head_fill_matched_total":
                assert sec_result is not None
                res = select_context(
                    question,
                    candidates,
                    strat,
                    cfg,
                    matched_total_cap=sec_result.total_chars,
                )
            else:
                res = select_context(question, candidates, strat, cfg)
                if strat == "section_query_select":
                    sec_result = res

            # Post-hoc containment evaluation (NEVER exposed to selector)
            gold_single = False
            any_single = False
            gold_hit_rank: int | None = None
            if ref_norm:
                for idx, (cand, spans) in enumerate(zip(candidates, res.doc_spans, strict=True)):
                    did = top5_doc_ids[idx]
                    for s, e in spans:
                        if ref_norm in normalize_text(cand.text[s:e]):
                            any_single = True
                            if did in gold_docs:
                                gold_single = True
                                if gold_hit_rank is None:
                                    gold_hit_rank = idx + 1
            joined_cov = bool(ref_norm and (ref_norm in normalize_text(res.rendered_context)))

            offsets_payload = [
                {
                    "rank": idx + 1,
                    "parent_doc_id": top5_doc_ids[idx],
                    "intervals": [[s, e] for s, e in spans],
                    "doc_chars": res.per_doc_chars[idx],
                }
                for idx, spans in enumerate(res.doc_spans)
            ]

            all_rows_by_strat[strat].append({
                "id": qid,
                "split": args.split,
                "strategy": strat,
                "is_impossible": is_imp,
                "missing_reference_answer": missing_ref,
                "answer_only_after_2000": after_2000,
                "gold_doc_ids": sorted(gold_docs),
                "top5_doc_ids": top5_doc_ids,
                "gold_in_top5": bool(gold_docs & set(top5_doc_ids)),
                "selected_offsets": offsets_payload,
                "actual_chars": res.total_chars,
                "num_spans": sum(len(sp) for sp in res.doc_spans),
                "selection_ms": round(res.elapsed_ms, 4),
                "gold_single_span_contains": gold_single,
                "any_single_span_contains": any_single,
                "joined_context_contains": joined_cov,
                "gold_single_span_hit_rank": gold_hit_rank,
            })

    # Verify baseline reproduction against Antigravity-Evidence-results
    base_raw = all_rows_by_strat["baseline_raw"]
    for br, er in zip(base_raw, evidence_rows, strict=True):
        assert br["joined_context_contains"] == er["context_contains_norm_answer"], (
            f"Baseline reproduction mismatch on {br['id']}: {br['joined_context_contains']} vs {er['context_contains_norm_answer']}"
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summaries = {s: summarize_strategy(rows) for s, rows in all_rows_by_strat.items()}

    if args.split == "eval":
        ev_sum = summaries["baseline_raw"]
        assert ev_sum["overall_refs"]["joined_context_n"] == 245 and ev_sum["overall_refs"]["n"] == 486
        assert ev_sum["after_2000"]["joined_context_n"] == 7 and ev_sum["after_2000"]["n"] == 108
        print("[selection] Confirmed exact eval baseline reproduction: 245/486 joined, 7/108 after_2000.", flush=True)

    comparisons: dict[str, Any] = {}
    base_cmp = all_rows_by_strat["baseline_single_chunk"]
    for s in STRATEGIES:
        if s in ("baseline_raw", "baseline_single_chunk"):
            continue
        comparisons[f"baseline_single_chunk_to_{s}"] = {
            "overall_gold_single": paired_delta(
                base_cmp, all_rows_by_strat[s], "gold_single_span_contains",
                lambda x: (not x["is_impossible"]) and (not x["missing_reference_answer"]),
            ),
            "after_2000_gold_single": paired_delta(
                base_cmp, all_rows_by_strat[s], "gold_single_span_contains",
                lambda x: (not x["is_impossible"]) and (not x["missing_reference_answer"]) and x["answer_only_after_2000"],
            ),
        }

    sec_rows = all_rows_by_strat["section_query_select"]
    for ctrl in ("adjacent_expand", "head_fill_equal_budget", "head_fill_greedy_10k", "head_fill_matched_per_doc", "head_fill_matched_total"):
        comparisons[f"{ctrl}_to_section_query_select"] = {
            "overall_gold_single": paired_delta(
                all_rows_by_strat[ctrl], sec_rows, "gold_single_span_contains",
                lambda x: (not x["is_impossible"]) and (not x["missing_reference_answer"]),
            ),
            "after_2000_gold_single": paired_delta(
                all_rows_by_strat[ctrl], sec_rows, "gold_single_span_contains",
                lambda x: (not x["is_impossible"]) and (not x["missing_reference_answer"]) and x["answer_only_after_2000"],
            ),
        }

    summary_payload = {
        "generated_at": datetime.now(UTC).isoformat(),
        "split": args.split,
        "note": "Post-summary exploratory analysis reusing fixed_window hybrid_rrf top-5 parent rankings.",
        "selection_module_sha256": mod_sha,
        "config_sha256": cfg_sha,
        "config": cfg.to_dict(),
        "summaries": summaries,
        "paired_comparisons": comparisons,
    }
    (RESULTS_DIR / f"summary_selection_{args.split}.json").write_text(
        json.dumps(summary_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    for strat, rows in all_rows_by_strat.items():
        (RESULTS_DIR / f"cases_selection_{args.split}_{strat}.json").write_text(
            json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    if args.split == "dev" and args.freeze_on_dev:
        frozen_payload = {
            "frozen_at": datetime.now(UTC).isoformat(),
            "selection_module_sha256": mod_sha,
            "config_sha256": cfg_sha,
            "config": cfg.to_dict(),
            "dev_summary_snapshot": {
                s: {
                    "gold_single": f"{summaries[s]['overall_refs']['gold_single_span_n']}/{summaries[s]['overall_refs']['n']}",
                    "after_2000": f"{summaries[s]['after_2000']['gold_single_span_n']}/{summaries[s]['after_2000']['n']}",
                    "mean_chars": summaries[s]["budget_all"]["chars_mean"],
                }
                for s in STRATEGIES
            },
        }
        FROZEN_FILE.write_text(json.dumps(frozen_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"[selection] Froze config & implementation hash to {FROZEN_FILE}", flush=True)

    for s in STRATEGIES:
        sm = summaries[s]
        ov = sm["overall_refs"]
        a2 = sm["after_2000"]
        bd = sm["budget_all"]
        print(
            f"  {s:26s} | gold_single={ov['gold_single_span_n']}/{ov['n']} ({100*ov['gold_single_span_rate']:.2f}%) "
            f"| any={ov['any_single_span_n']} joined={ov['joined_context_n']} "
            f"| a2k={a2['gold_single_span_n']}/{a2['n']} "
            f"| chars_mean={bd['chars_mean']} p95={bd['chars_p95']} max={bd['chars_max']} "
            f"| p95_ms={bd['selection_ms_p95']}"
        )


if __name__ == "__main__":
    main()
