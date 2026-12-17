#!/usr/bin/env python3
"""Deep dataset audit for TechQA-RAG-Eval and MetaRAG (dev only).

Outputs:
  - /usr/agent/Antigravity-PublicRAG-results/dataset_audit.json
  - /usr/agent/Antigravity-PublicRAG-results/techqa_frozen_split.json
"""
from __future__ import annotations

import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

DATA_ROOT = Path("/usr/agent/Antigravity-PublicRAG-data")
RESULTS_ROOT = Path("/usr/agent/Antigravity-PublicRAG-results")


def pct(vals: list[int], p: float) -> int:
    if not vals:
        return 0
    s = sorted(vals)
    return s[min(len(s) - 1, max(0, math.ceil(p * len(s)) - 1))]


def build_doc_grouped_split(
    records: list[dict[str, Any]], dev_ratio: float = 0.2, seed: int = 20261215
) -> dict[str, Any]:
    """Deterministic document-grouped dev/eval split (NOT an official test set)."""
    rng = random.Random(seed)
    doc_to_qids: dict[str, list[str]] = defaultdict(list)
    unanswerable_qids: list[str] = []

    for r in records:
        qid = r["id"]
        if r.get("is_impossible"):
            unanswerable_qids.append(qid)
        else:
            ctxs = r.get("contexts") or []
            primary_doc = ctxs[0].get("filename", f"__MISSING_DOC_{qid}") if ctxs else f"__MISSING_DOC_{qid}"
            doc_to_qids[primary_doc].append(qid)

    docs = sorted(doc_to_qids.keys())
    rng.shuffle(docs)
    target_ans_dev = round(sum(len(v) for v in doc_to_qids.values()) * dev_ratio)
    dev_ids: list[str] = []
    eval_ids: list[str] = []
    ans_dev_count = 0
    for d in docs:
        qids = sorted(doc_to_qids[d])
        if ans_dev_count < target_ans_dev:
            dev_ids.extend(qids)
            ans_dev_count += len(qids)
        else:
            eval_ids.extend(qids)

    unanswerable_sorted = sorted(unanswerable_qids)
    rng.shuffle(unanswerable_sorted)
    n_unans_dev = round(len(unanswerable_sorted) * dev_ratio)
    dev_ids.extend(unanswerable_sorted[:n_unans_dev])
    eval_ids.extend(unanswerable_sorted[n_unans_dev:])

    dev_set = set(dev_ids)
    eval_set = set(eval_ids)
    assert len(dev_set & eval_set) == 0
    assert len(dev_set) + len(eval_set) == len(records)

    return {
        "note": "Deterministic document-grouped split frozen before any parameter tuning; NOT an official test split.",
        "seed": seed,
        "dev_ratio_target": dev_ratio,
        "dev_count": len(dev_ids),
        "eval_count": len(eval_ids),
        "dev_ids": sorted(dev_ids),
        "eval_ids": sorted(eval_ids),
    }


def audit_techqa() -> tuple[dict[str, Any], dict[str, Any]]:
    t_dir = DATA_ROOT / "techqa"
    records = json.loads((t_dir / "train.json").read_text(encoding="utf-8"))
    corpus_dir = t_dir / "corpus" / "corpus"
    if not corpus_dir.exists():
        corpus_dir = t_dir / "corpus"
    corpus_files = {p.name: p for p in corpus_dir.rglob("*") if p.is_file()}

    qids = [r["id"] for r in records]
    dup_qids = len(qids) - len(set(qids))
    dup_questions = len(records) - len({r["question"].strip() for r in records})

    answerable = [r for r in records if not r.get("is_impossible")]
    unanswerable = [r for r in records if r.get("is_impossible")]

    missing_context_ans = sum(1 for r in answerable if not r.get("contexts"))
    missing_answer_ans = sum(1 for r in answerable if not (r.get("answer") or "").strip())
    unans_with_context = sum(1 for r in unanswerable if r.get("contexts"))
    unans_with_answer = sum(1 for r in unanswerable if (r.get("answer") or "").strip())

    total_ev_refs = 0
    mapped_ev_refs = 0
    unmapped_files: list[str] = []
    ans_all_mapped = 0
    context_counts = Counter()

    for r in answerable:
        ctxs = r.get("contexts") or []
        context_counts[len(ctxs)] += 1
        all_ok = bool(ctxs)
        for c in ctxs:
            total_ev_refs += 1
            fn = c.get("filename", "")
            if fn in corpus_files:
                mapped_ev_refs += 1
            else:
                all_ok = False
                unmapped_files.append(fn)
        if all_ok:
            ans_all_mapped += 1

    # Measure corpus lengths
    char_lens: list[int] = []
    empty_corpus_files = 0
    for p in corpus_files.values():
        txt = p.read_text(encoding="utf-8", errors="replace")
        n = len(txt.strip())
        if n == 0:
            empty_corpus_files += 1
        char_lens.append(n)

    split = build_doc_grouped_split(records)

    audit = {
        "total_records": len(records),
        "unique_ids": len(set(qids)),
        "duplicate_ids": dup_qids,
        "duplicate_questions": dup_questions,
        "answerable_count": len(answerable),
        "unanswerable_count": len(unanswerable),
        "answerable_missing_contexts": missing_context_ans,
        "answerable_missing_answer": missing_answer_ans,
        "unanswerable_with_contexts": unans_with_context,
        "unanswerable_with_nonempty_answer": unans_with_answer,
        "contexts_per_answerable_hist": dict(sorted(context_counts.items())),
        "corpus_file_count": len(corpus_files),
        "empty_corpus_files": empty_corpus_files,
        "corpus_char_len_p50": pct(char_lens, 0.50),
        "corpus_char_len_p95": pct(char_lens, 0.95),
        "corpus_char_len_max": max(char_lens) if char_lens else 0,
        "total_evidence_refs": total_ev_refs,
        "mapped_evidence_refs": mapped_ev_refs,
        "evidence_mapping_rate": round(mapped_ev_refs / max(1, total_ev_refs), 6),
        "answerable_all_evidence_mapped": ans_all_mapped,
        "unmapped_filenames_sample": unmapped_files[:10],
        "frozen_split_summary": {
            "seed": split["seed"],
            "dev_count": split["dev_count"],
            "eval_count": split["eval_count"],
        },
    }
    return audit, split


def audit_metarag() -> dict[str, Any]:
    m_dir = DATA_ROOT / "metarag"
    dev = [
        json.loads(line)
        for line in (m_dir / "data/queries/dev.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    corpus_by_id: dict[str, dict[str, Any]] = {}
    char_lens: list[int] = []
    with (m_dir / "data/corpus/corpus.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            doc = json.loads(line)
            corpus_by_id[doc["document_id"]] = doc
            char_lens.append(len((doc.get("text") or "").strip()))

    qids = [q["query_id"] for q in dev]
    splits = Counter(q.get("split") for q in dev)
    ann_levels = Counter(q.get("annotation_level") for q in dev)

    ans_doc_in_corpus = 0
    silver_all_in_corpus = 0
    known_overlaps_target = 0
    known_overlaps_silver = 0

    leak_url = 0
    leak_issue_num = 0
    leak_any = 0
    leak_examples: list[dict[str, Any]] = []
    silver_samples: list[dict[str, Any]] = []

    for idx, q in enumerate(dev):
        ans_id = q["answer_document_id"]
        silver = q.get("silver_evidence_path") or []
        known = set(q.get("known_context_document_ids") or [])
        if ans_id in corpus_by_id:
            ans_doc_in_corpus += 1
        if silver and all(d in corpus_by_id for d in silver):
            silver_all_in_corpus += 1
        if ans_id in known:
            known_overlaps_target += 1
        if set(silver) & known:
            known_overlaps_silver += 1

        # Check direct-reference leakage in query + query_context
        combined = f"{q.get('query', '')}\n{q.get('query_context', '')}"
        target_url = q.get("target_issue_url") or ""
        m_num = re.search(r"/issues/(\d+)$", target_url)
        target_num = m_num.group(1) if m_num else ""
        has_url = bool(target_url and target_url in combined)
        has_num = bool(target_num and re.search(rf"(?<!\d)#{re.escape(target_num)}(?!\d)", combined))
        if has_url:
            leak_url += 1
        if has_num:
            leak_issue_num += 1
        if has_url or has_num:
            leak_any += 1
            if len(leak_examples) < 8:
                leak_examples.append({
                    "query_id": q["query_id"],
                    "target_issue_url": target_url,
                    "has_target_url_in_context": has_url,
                    "has_hash_num_in_context": has_num,
                    "query": q["query"][:120],
                })

        if idx % 10 == 0 and len(silver_samples) < 10:
            ans_doc = corpus_by_id.get(ans_id, {})
            silver_samples.append({
                "query_id": q["query_id"],
                "repo": q.get("source_repo_name"),
                "query": q.get("query", "")[:140],
                "target_issue_url": target_url,
                "answer_document_id": ans_id,
                "silver_path_len": len(silver),
                "author_association": ans_doc.get("author_association"),
                "answer_doc_snippet": (ans_doc.get("text") or "")[:240].replace("\n", " "),
                "reference_answer_snippet": (q.get("reference_answer") or "")[:240].replace("\n", " "),
            })

    return {
        "dev_count": len(dev),
        "unique_query_ids": len(set(qids)),
        "splits_seen": dict(splits),
        "annotation_levels": dict(ann_levels),
        "corpus_doc_count": len(corpus_by_id),
        "corpus_char_len_p50": pct(char_lens, 0.50),
        "corpus_char_len_p95": pct(char_lens, 0.95),
        "corpus_char_len_max": max(char_lens) if char_lens else 0,
        "answer_doc_in_corpus": ans_doc_in_corpus,
        "silver_path_all_in_corpus": silver_all_in_corpus,
        "known_context_overlaps_target": known_overlaps_target,
        "known_context_overlaps_silver": known_overlaps_silver,
        "context_direct_reference_leakage": {
            "has_target_url": leak_url,
            "has_hash_issue_number": leak_issue_num,
            "any_direct_reference": leak_any,
            "examples": leak_examples,
        },
        "silver_label_manual_inspection_sample": silver_samples,
    }


def main() -> None:
    techqa_audit, techqa_split = audit_techqa()
    metarag_audit = audit_metarag()

    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    (RESULTS_ROOT / "techqa_frozen_split.json").write_text(
        json.dumps(techqa_split, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    audit = {"techqa": techqa_audit, "metarag_dev": metarag_audit}
    (RESULTS_ROOT / "dataset_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "techqa": techqa_audit,
        "metarag_dev": {k: v for k, v in metarag_audit.items() if k != "silver_label_manual_inspection_sample"},
    }, ensure_ascii=False, indent=2))
    print("\n=== METARAG SILVER SAMPLE (first 5) ===")
    for s in metarag_audit["silver_label_manual_inspection_sample"][:5]:
        print(f"- {s['query_id']} ({s['repo']}, assoc={s['author_association']}): Q={s['query'][:90]}")
        print(f"  doc={s['answer_document_id']} snippet={s['answer_doc_snippet'][:160]}")


if __name__ == "__main__":
    main()
