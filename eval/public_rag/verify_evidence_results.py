#!/usr/bin/env python3
"""Independent verification script: recomputes all summary metrics directly from per-case JSONs
and asserts exact match with summary_<strategy>_<split>.json, plus computes cross-strategy paired
transitions and failure case samples.
"""
from __future__ import annotations

import json
import math
from typing import Any

if __package__:
    from . import eval_paths as paths
else:
    import eval_paths as paths

RESULTS_DIR = paths.REPORTS / "evidence"
STRATEGIES = ("truncated_2400", "fixed_window", "title_paragraph")
SPLITS = ("dev", "eval")
ARMS = ("bm25_only", "bge_only", "hybrid_rrf")


def pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    return round(s[min(len(s) - 1, max(0, math.ceil(p * len(s)) - 1))], 2)


def paired_delta(base_rows: list[dict], target_rows: list[dict], key: str, pred) -> dict[str, Any]:
    bm = {r["id"]: r for r in base_rows if pred(r)}
    tm = {r["id"]: r for r in target_rows if pred(r)}
    imp, reg = [], []
    for qid, br in bm.items():
        tr = tm[qid]
        bo = bool(br[key] == 1.0) if isinstance(br[key], float) else bool(br[key])
        to = bool(tr[key] == 1.0) if isinstance(tr[key], float) else bool(tr[key])
        if (not bo) and to:
            imp.append(qid)
        elif bo and (not to):
            reg.append(qid)
    return {"improved": len(imp), "regressed": len(reg), "net": len(imp) - len(reg), "imp_sample": imp[:5], "reg_sample": reg[:5]}


def main() -> None:
    checked = 0
    report_data: dict[str, Any] = {"verified_files": 0, "tables": {}, "cross_strategy_eval_transitions": {}, "failure_samples": {}}

    for strat in STRATEGIES:
        for sp in SPLITS:
            sum_path = RESULTS_DIR / f"summary_{strat}_{sp}.json"
            if not sum_path.exists():
                raise FileNotFoundError(f"Missing summary: {sum_path}")
            summary = json.loads(sum_path.read_text(encoding="utf-8"))
            report_data["tables"].setdefault(sp, {})[strat] = {
                "corpus_chunks": summary["corpus_chunks"],
                "index_cost": summary["index_cost"],
                "arms": {},
            }
            for arm in ARMS:
                c_path = RESULTS_DIR / f"cases_{strat}_{sp}_{arm}.json"
                rows = json.loads(c_path.read_text(encoding="utf-8"))
                s_arm = summary["summaries"][arm]

                # Independent recomputation
                ans = [r for r in rows if not r["is_impossible"]]
                unans = [r for r in rows if r["is_impossible"]]
                after_2000 = [r for r in ans if r["answer_only_after_2000"]]
                ans_ref = [r for r in ans if not r["missing_reference_answer"]]

                assert len(rows) == s_arm["total_n"]
                assert len(ans) == s_arm["answerable_n"]
                assert len(unans) == s_arm["unanswerable_n"]

                r5 = round(sum(r["recall_at_5"] for r in ans) / len(ans), 4)
                r10 = round(sum(r["recall_at_10"] for r in ans) / len(ans), 4)
                mrr10 = round(sum(r["mrr_at_10"] for r in ans) / len(ans), 4)
                ev_n = sum(1 for r in ans_ref if r["context_contains_norm_answer"])
                a2k_ev_n = sum(1 for r in after_2000 if r["context_contains_norm_answer"])
                fref_n = sum(1 for r in ans if r["extractive_refused"])
                unans_ret_n = sum(1 for r in unans if not r["extractive_refused"])
                cold_p95 = pct([r["cold_end_to_end_ms"] for r in rows], 0.95)

                assert r5 == s_arm["answerable"]["recall_at_5"], (strat, sp, arm, r5, s_arm["answerable"]["recall_at_5"])
                assert r10 == s_arm["answerable"]["recall_at_10"]
                assert mrr10 == s_arm["answerable"]["mrr_at_10"]
                assert ev_n == s_arm["answerable"]["evidence_containment_n"]
                assert a2k_ev_n == s_arm["answer_only_after_2000"]["evidence_containment_n"]
                assert fref_n == s_arm["answerable"]["false_refusal_n"]
                assert unans_ret_n == s_arm["unanswerable"]["unanswerable_return_n"]
                assert cold_p95 == s_arm["timing"]["cold_end_to_end_ms_p95"]

                # Check every context passage respects uniform <=2000 char cap
                for r in rows:
                    assert len(r["top5_context_offsets"]) <= 5
                    for p in r["top5_context_offsets"]:
                        assert p["text_len"] <= 2000
                        assert p["char_end"] >= p["char_start"]

                checked += 1
                report_data["tables"][sp][strat]["arms"][arm] = s_arm

    # Cross-strategy paired transitions on eval (hybrid_rrf & bge_only)
    for arm in ("bm25_only", "bge_only", "hybrid_rrf"):
        base = json.loads((RESULTS_DIR / f"cases_truncated_2400_eval_{arm}.json").read_text())
        for target_s in ("fixed_window", "title_paragraph"):
            targ = json.loads((RESULTS_DIR / f"cases_{target_s}_eval_{arm}.json").read_text())
            report_data["cross_strategy_eval_transitions"][f"truncated_2400_to_{target_s}_{arm}"] = {
                "all_ans_r10": paired_delta(base, targ, "recall_at_10", lambda r: not r["is_impossible"]),
                "all_ans_ev_containment": paired_delta(
                    base, targ, "context_contains_norm_answer", lambda r: (not r["is_impossible"]) and (not r["missing_reference_answer"])
                ),
                "after_2000_r10": paired_delta(base, targ, "recall_at_10", lambda r: r["answer_only_after_2000"]),
                "after_2000_ev_containment": paired_delta(
                    base, targ, "context_contains_norm_answer", lambda r: r["answer_only_after_2000"]
                ),
            }

    # Failure case samples on eval hybrid_rrf: gold doc in top-5 of after_2000 yet context_contains_norm_answer=False
    fw_eval = json.loads((RESULTS_DIR / "cases_fixed_window_eval_hybrid_rrf.json").read_text())
    tp_eval = json.loads((RESULTS_DIR / "cases_title_paragraph_eval_hybrid_rrf.json").read_text())
    tr_eval = json.loads((RESULTS_DIR / "cases_truncated_2400_eval_hybrid_rrf.json").read_text())
    tr_map = {r["id"]: r for r in tr_eval}
    tp_map = {r["id"]: r for r in tp_eval}

    gold_hit_but_no_ans = []
    chunking_rescued = []
    for r in fw_eval:
        if r["answer_only_after_2000"]:
            if r["recall_at_5"] == 1.0 and not r["context_contains_norm_answer"]:
                gold_off = [p for p in r["top5_context_offsets"] if p["parent_doc_id"] in r["gold_doc_ids"]]
                gold_hit_but_no_ans.append({"id": r["id"], "gold": r["gold_doc_ids"], "winning_chunk": gold_off[0] if gold_off else None})
            if r["context_contains_norm_answer"] and not tr_map[r["id"]]["context_contains_norm_answer"]:
                gold_off = [p for p in r["top5_context_offsets"] if p["parent_doc_id"] in r["gold_doc_ids"]]
                chunking_rescued.append({"id": r["id"], "gold": r["gold_doc_ids"], "winning_chunk": gold_off[0] if gold_off else None, "tp_contains": tp_map[r["id"]]["context_contains_norm_answer"]})

    report_data["verified_files"] = checked
    report_data["failure_samples"] = {
        "after_2000_gold_in_top5_but_chunk_missed_answer_count": len(gold_hit_but_no_ans),
        "after_2000_gold_in_top5_but_chunk_missed_answer_sample": gold_hit_but_no_ans[:5],
        "after_2000_rescued_by_fixed_window_count": len(chunking_rescued),
        "after_2000_rescued_by_fixed_window_sample": chunking_rescued[:5],
    }
    (RESULTS_DIR / "verified_summary.json").write_text(json.dumps(report_data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"VERIFIED OK: {checked} per-case files matched summaries 100%!")
    print("CROSS-STRATEGY EVAL TRANSITIONS (hybrid_rrf):")
    for k, v in report_data["cross_strategy_eval_transitions"].items():
        if k.endswith("hybrid_rrf") or k.endswith("bge_only"):
            print(f"  {k}: R@10={v['all_ans_r10']['net']:+d} (+{v['all_ans_r10']['improved']}/-{v['all_ans_r10']['regressed']}) | ev={v['all_ans_ev_containment']['net']:+d} | >2000_R@10={v['after_2000_r10']['net']:+d} | >2000_ev={v['after_2000_ev_containment']['net']:+d} (+{v['after_2000_ev_containment']['improved']}/-{v['after_2000_ev_containment']['regressed']})")
    print("FAILURE SAMPLES:", json.dumps(report_data["failure_samples"], indent=2))


if __name__ == "__main__":
    main()
