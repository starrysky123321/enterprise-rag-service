"""Replay frozen candidate lists with service fusion and authorized-chunk selection."""

import argparse
import json
from functools import lru_cache
from pathlib import Path

from src.rag.evidence import EvidenceText, select_local_evidence
from src.rag.models import RetrievedChunk
from src.rag.retrieval.answerability import AnswerabilityGate
from src.rag.retrieval.rrf import reciprocal_rank_fusion
from src.rag.retrieval.sections import select_sections


def norm(t):
    return " ".join(t.lower().split())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    records = {r["id"]: r for r in json.loads((args.data / "train.json").read_text())}
    gate = AnswerabilityGate.load(str(args.out / "gate.json"))
    cases = {
        c["id"]: c for c in json.loads((args.root / "cases_eval_BC_chunk_w4_k10.json").read_text())
    }

    @lru_cache(maxsize=4096)
    def doc(d):
        return (args.data / "corpus/corpus" / Path(d).name).read_text(errors="replace").strip()

    metrics = {}
    results = []
    for row in json.loads((args.root / "raw_top100_eval.json").read_text()):
        r = records[row["id"]]
        routes = {}
        for route in ["bm25", "dense"]:
            routes[route] = [
                RetrievedChunk(
                    h["parent_doc_id"],
                    h["chunk_id"],
                    "",
                    doc(h["parent_doc_id"])[h["char_start"] : h["char_end"]],
                    h["score"] if route == "bm25" else 1 / (3 - 2 * h["score"]),
                )
                for h in row[route + "_top100"]
            ]
        hits = reciprocal_rank_fusion(routes, rrf_k=10, keyword_weight=0.4, limit=100)
        selected = select_sections(r["question"], hits)
        c = cases.pop(r["id"])
        assert list(dict.fromkeys(h.doc_id for h in selected)) == c["top5_doc_ids"]
        assert len("\n".join(x.text for x in selected)) <= 10000
        groups = {"anchors": selected[:5], "sections": selected}
        for name, items in groups.items():
            supports = select_local_evidence(
                r["question"],
                [EvidenceText(x.text, None, (x.raw_scores or {}).get("dense", 0)) for x in items],
                limit=4,
            )
            ref = norm(r.get("answer") or "")
            covered = bool(
                ref and any(x.doc_id in c["gold_doc_ids"] and ref in norm(x.text) for x in items)
            )
            for mode in ("local", "local_gate"):
                accept = bool(supports) and (
                    mode == "local" or gate.probability(hits) >= gate.threshold
                )
                key = name + "_" + mode
                m = metrics.setdefault(
                    key, dict(covered=0, retained=0, false_refusal=0, false_pass=0)
                )
                m["covered"] += covered
                m["retained"] += covered and accept
                m["false_refusal"] += not r["is_impossible"] and not accept
                m["false_pass"] += bool(r["is_impossible"]) and accept
                results.append(dict(id=r["id"], arm=key, covered=covered, accept=accept))
    assert not cases
    for stem, obj in [("service_replay", metrics), ("service_cases", results)]:
        (args.out / (stem + ".json")).write_text(json.dumps(obj, indent=2))
    print(metrics)


if __name__ == "__main__":
    main()
