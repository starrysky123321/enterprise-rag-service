"""Recompute the published TechQA metrics from frozen per-question outcomes."""

import csv
from collections import Counter
from pathlib import Path


def main():
    with Path(__file__).with_name("outcomes.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != len({r["id"] for r in rows}):
        raise ValueError("Duplicate question ID")

    def check(name, count, total, expected):
        if (count, total) != expected:
            raise ValueError(f"{name}: got {count}/{total}, expected {expected}")
        print(f"{name:<24} {count}/{total}  {count / total:.2%}")

    for key, hits in (("bm25_hit5", 283), ("hybrid_hit5", 346)):
        values = [int(row[key]) for row in rows if row[key]]
        check(key, sum(values), len(values), (hits, 488))

    for arm, strict, inclusive, answered in [
        ("A", 180, 291, 134), ("B", 212, 342, 155), ("C", 239, 363, 159)
    ]:
        counts = Counter(row[arm] for row in rows if row[arm])
        negative = counts["UNANS_ANSWERED"] + counts["TRUE_REFUSAL"]
        positive = counts.total() - negative
        correct = counts["CORRECT"]
        check(arm + " strict", correct, positive, (strict, 486))
        check(arm + " incl. partial", correct + counts["PARTIAL"], positive, (inclusive, 486))
        check(arm + " unanswerable answered", counts["UNANS_ANSWERED"], negative, (answered, 240))


if __name__ == "__main__":
    main()
