"""Frozen evaluation on the Phase04 precomputed candidate lists. No generation."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from src.rag.models import RetrievedChunk
from src.rag.retrieval.answerability import FEATURES, AnswerabilityGate, features
from src.rag.retrieval.rrf import reciprocal_rank_fusion


def read(root, split):
    def load(stem):
        return json.loads((root / (stem + ".json")).read_text())

    cases = {r["id"]: r for r in load(f"cases_{split}_BC_chunk_w4_k10")}
    for row in load(f"raw_top100_{split}"):
        routes = {}
        for route in ("bm25", "dense"):
            routes[route] = [
                RetrievedChunk(
                    h["parent_doc_id"],
                    h["chunk_id"],
                    "",
                    "",
                    h["score"] if route == "bm25" else 1 / (3 - 2 * h["score"]),
                )
                for h in row[route + "_top100"]
            ]
        hits = reciprocal_rank_fusion(routes, rrf_k=10, keyword_weight=0.4)
        case = cases.pop(row["id"])
        assert list(dict.fromkeys(h.doc_id for h in hits))[:5] == case["top5_doc_ids"]
        yield case, hits[:8]
    assert not cases


def fit(xs, y):
    # Fixed L2 penalty and equal total weight per class, 0.5 cutoff; no eval sweep.
    mean, scale = xs.mean(0), xs.std(0).clip(min=1e-6)
    z = np.column_stack([np.ones(len(xs)), (xs - mean) / scale])
    b = np.zeros(z.shape[1])
    reg = np.eye(len(b)) * 4
    reg[0, 0] = 0
    sample = np.where(y, 0.5 / y.mean(), 0.5 / (1 - y.mean()))
    for _ in range(40):
        p = 1 / (1 + np.exp(-np.clip(z @ b, -50, 50)))
        grad = z.T @ ((p - y) * sample) + reg @ b
        hess = (z.T * (sample * p * (1 - p))) @ z + reg
        step = np.linalg.solve(hess, grad)
        b -= step
        if np.linalg.norm(step) < 1e-7:
            break
    w = b[1:] / scale
    return {
        "features": list(FEATURES),
        "weights": w.tolist(),
        "intercept": float(b[0] - mean @ w),
        "threshold": 0.5,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("questions", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    questions = {
        r["id"]: " ".join(r["question"].casefold().split())
        for r in json.loads(args.questions.read_text())
    }
    dev = list(read(args.root, "dev"))
    train = {}
    for c, h in dev:
        train.setdefault(questions[c["id"]], []).append((c, h))
    unique = [v[0] for v in train.values() if len({c["is_impossible"] for c, _ in v}) == 1]
    params = fit(
        np.array([features(h) for _, h in unique]),
        np.array([int(not c["is_impossible"]) for c, _ in unique]),
    )
    path = args.out / "gate.json"
    path.write_text(json.dumps(params, indent=2))
    gate = AnswerabilityGate.load(str(path))
    # Exploratory, recall-favoring operating point from dev positives only.
    positive_scores = [gate.probability(h) for c, h in unique if not c["is_impossible"]]
    cut = float(np.quantile(positive_scores, 0.1))
    (args.out / "gate_recall.json").write_text(json.dumps(dict(params, threshold=cut), indent=2))
    data = list(read(args.root, "eval"))
    rows = []
    for c, h in data:
        p = gate.probability(h)
        rows.append(
            dict(
                id=c["id"],
                answerable=not c["is_impossible"],
                covered=bool(c["gold_single_span_contains"]),
                prob=p,
                passed=p >= gate.threshold,
            )
        )
    (args.out / "cases.json").write_text(json.dumps(rows, indent=1))

    def report(rows):
        pos = [r for r in rows if r["answerable"]]
        neg = [r for r in rows if not r["answerable"]]
        tp = sum(r["passed"] for r in pos)
        tn = sum(not r["passed"] for r in neg)
        return dict(
            n=len(rows),
            positive=len(pos),
            negative=len(neg),
            tp=tp,
            tn=tn,
            false_refusal=len(pos) - tp,
            false_pass=len(neg) - tn,
            balanced_accuracy=(tp / len(pos) + tn / len(neg)) / 2,
            covered=sum(r["covered"] for r in pos),
            retained=sum(r["passed"] and r["covered"] for r in pos),
        )

    grouped = {}
    for r in rows:
        key = questions[r["id"]]
        if key not in train:
            grouped.setdefault(key, []).append(r)
    clean = [v[0] for v in grouped.values() if len({r["answerable"] for r in v}) == 1]
    summary = dict(
        fit_n=len(unique),
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        eval=report(rows),
        unique_disjoint=report(clean),
    )
    summary["recall_cut"] = cut
    summary["recall_eval"] = report([dict(r, passed=r["prob"] >= cut) for r in rows])
    summary["recall_unique_disjoint"] = report([dict(r, passed=r["prob"] >= cut) for r in clean])
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(summary)


if __name__ == "__main__":
    main()
