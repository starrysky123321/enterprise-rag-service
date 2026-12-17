#!/usr/bin/env python3
"""Shared retrieval, full-hash caching, explicit query timing, and evaluation utilities for PublicRAG."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sqlite3
import subprocess
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.rag.evidence import EvidenceText, select_local_evidence

ROOT = Path(__file__).resolve().parents[2]

TOKEN_RE = re.compile(r"[a-z0-9]+")
STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being", "to", "of",
    "in", "on", "for", "with", "at", "by", "from", "as", "it", "this", "that", "and",
    "or", "not", "but", "if", "so", "do", "does", "did", "can", "could", "would",
    "should", "have", "has", "had", "what", "which", "who", "how", "when", "where",
    "why", "i", "we", "you", "they", "my", "our", "your", "their", "me", "us",
}


def content_tokens(text: str) -> set[str]:
    return {t for t in TOKEN_RE.findall(text.lower()) if len(t) > 1 and t not in STOPWORDS}


def lexical_overlap(query: str, target_text: str) -> float:
    qt = content_tokens(query)
    if not qt:
        return 0.0
    dt = content_tokens(target_text)
    return len(qt & dt) / len(qt)


def overlap_bucket(score: float) -> str:
    if score < 0.20:
        return "low (<0.20)"
    if score < 0.45:
        return "mid (0.20-0.45)"
    return "high (>=0.45)"


def pct(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, math.ceil(p * len(s)) - 1))
    return round(s[idx], 2)


def compute_corpus_sha256(item_ids: list[str], item_texts: list[str]) -> str:
    """Deterministic SHA256 covering ALL item IDs and FULL item texts."""
    h = hashlib.sha256()
    for iid, txt in zip(item_ids, item_texts, strict=True):
        h.update(iid.encode("utf-8"))
        h.update(b"\x00")
        h.update(txt.encode("utf-8", errors="replace"))
        h.update(b"\x01")
    return h.hexdigest()


def build_embedding_cache_key(
    *,
    corpus_sha256: str,
    model_sha256: str,
    preprocessing_config: dict[str, Any],
) -> str:
    """Cache key covering full corpus hash, model version/SHA256, preprocessing, and chunking config."""
    payload = {
        "corpus_sha256": corpus_sha256,
        "model_sha256": model_sha256,
        "preprocessing_config": preprocessing_config,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True, slots=True)
class QueryEmbedResult:
    vector: np.ndarray
    cache_hit: bool
    query_embed_ms: float       # 0.0 on cache hit; actual encode time on miss
    real_query_embed_ms: float  # true measured encode time (even when served from cache)


class QueryEmbedder:
    """Explicit query embedding cache that separates cache_hit, encode_ms, and cold encode_ms.

    Never guesses timing by comparing elapsed durations.
    """

    def __init__(self, embed_fn: Any) -> None:
        self._embed_fn = embed_fn
        self._cache: dict[str, tuple[np.ndarray, float]] = {}

    def encode(self, query_key: str, text: str) -> QueryEmbedResult:
        if query_key in self._cache:
            vec, real_ms = self._cache[query_key]
            return QueryEmbedResult(
                vector=vec,
                cache_hit=True,
                query_embed_ms=0.0,
                real_query_embed_ms=real_ms,
            )
        t0 = perf_counter()
        vec = self._embed_fn(text)
        enc_ms = (perf_counter() - t0) * 1000.0
        self._cache[query_key] = (vec, enc_ms)
        return QueryEmbedResult(
            vector=vec,
            cache_hit=False,
            query_embed_ms=enc_ms,
            real_query_embed_ms=enc_ms,
        )


def fts5_query(text: str, max_terms: int = 32) -> str:
    """Build a safe SQLite FTS5 OR query from alphanumeric tokens."""
    seen: set[str] = set()
    terms: list[str] = []
    for tok in TOKEN_RE.findall(text.lower()):
        if len(tok) < 2 or tok in STOPWORDS or tok in seen:
            continue
        seen.add(tok)
        terms.append(f'"{tok}"')
        if len(terms) >= max_terms:
            break
    return " OR ".join(terms)


class SQLiteFTS5BM25:
    """Persistent, bounded-memory SQLite FTS5 BM25 index with full-corpus SHA256 cache validation."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(db_path))
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA synchronous=NORMAL;")

    def is_populated(self, expected_count: int, expected_sha256: str | None = None) -> bool:
        try:
            row = self.conn.execute("SELECT COUNT(*) FROM docs_meta").fetchone()
            if not row or row[0] != expected_count:
                return False
            if expected_sha256 is not None:
                srow = self.conn.execute(
                    "SELECT value FROM index_info WHERE key = 'corpus_sha256'"
                ).fetchone()
                return bool(srow and srow[0] == expected_sha256)
            return True
        except sqlite3.OperationalError:
            return False

    def build(self, docs: list[tuple[str, str]], corpus_sha256: str | None = None) -> bool:
        """Build index if not already populated with matching count & corpus_sha256. Returns True if cached."""
        if self.is_populated(len(docs), corpus_sha256):
            return True
        self.conn.executescript(
            """
            DROP TABLE IF EXISTS docs_fts;
            DROP TABLE IF EXISTS docs_meta;
            DROP TABLE IF EXISTS index_info;
            CREATE TABLE index_info (key TEXT PRIMARY KEY, value TEXT);
            CREATE TABLE docs_meta (doc_id TEXT PRIMARY KEY);
            CREATE VIRTUAL TABLE docs_fts USING fts5(doc_id UNINDEXED, text, tokenize='porter unicode61');
            """
        )
        with self.conn:
            if corpus_sha256 is not None:
                self.conn.execute(
                    "INSERT INTO index_info (key, value) VALUES ('corpus_sha256', ?)",
                    (corpus_sha256,),
                )
            self.conn.executemany("INSERT INTO docs_meta (doc_id) VALUES (?)", [(d,) for d, _ in docs])
            self.conn.executemany("INSERT INTO docs_fts (doc_id, text) VALUES (?, ?)", docs)
        return False

    def search(
        self, query: str, top_k: int = 50, exclude_ids: set[str] | None = None
    ) -> list[tuple[str, float]]:
        q = fts5_query(query)
        if not q:
            return []
        fetch_k = top_k + (len(exclude_ids) if exclude_ids else 0) + 10
        rows = self.conn.execute(
            "SELECT doc_id, bm25(docs_fts) AS score FROM docs_fts WHERE docs_fts MATCH ? ORDER BY score LIMIT ?",
            (q, fetch_k),
        ).fetchall()
        out: list[tuple[str, float]] = []
        for doc_id, neg_score in rows:
            if exclude_ids and doc_id in exclude_ids:
                continue
            out.append((doc_id, float(-neg_score)))
            if len(out) >= top_k:
                break
        return out

    def close(self) -> None:
        self.conn.close()


class OfflineMLWorker:
    """IPC client for eval/offline_model_worker.py (verified local BGE + MiniLM)."""

    def __init__(self, python_bin: str | None = None) -> None:
        worker = ROOT / "eval" / "offline_model_worker.py"
        env = dict(os.environ)
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
        self._proc = subprocess.Popen(
            [python_bin or os.getenv("RAG_ML_PYTHON") or sys.executable, str(worker)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
            bufsize=1,
        )
        assert self._proc.stdout is not None and self._proc.stdin is not None
        line = self._proc.stdout.readline()
        if not line:
            err = self._proc.stderr.read() if self._proc.stderr else ""
            raise RuntimeError(f"Offline worker failed: {err}")
        self.meta = json.loads(line)
        if not self.meta.get("ready"):
            raise RuntimeError(f"Offline worker not ready: {self.meta}")

    def _call(self, payload: dict[str, Any]) -> dict[str, Any]:
        assert self._proc.stdin is not None and self._proc.stdout is not None
        self._proc.stdin.write(json.dumps(payload) + "\n")
        self._proc.stdin.flush()
        line = self._proc.stdout.readline()
        if not line:
            err = self._proc.stderr.read() if self._proc.stderr else ""
            raise RuntimeError(f"Offline worker crashed: {err}")
        resp = json.loads(line)
        if "error" in resp:
            raise RuntimeError(resp["error"])
        return resp

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        vecs = self._call({"op": "embed_docs", "texts": texts})["vectors"]
        return np.asarray(vecs, dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        vec = self._call({"op": "embed_query", "text": text})["vector"]
        return np.asarray(vec, dtype=np.float32)

    def rerank(self, query: str, texts: list[str]) -> list[float]:
        return [float(x) for x in self._call({"op": "rerank", "query": query, "texts": texts})["scores"]]

    def close(self) -> None:
        try:
            if self._proc.stdin:
                self._proc.stdin.write(json.dumps({"op": "quit"}) + "\n")
                self._proc.stdin.flush()
            self._proc.wait(timeout=5)
        except Exception:
            self._proc.kill()


def load_or_build_embeddings(
    cache_prefix: Path,
    doc_ids: list[str],
    doc_texts: list[str],
    worker: OfflineMLWorker,
    chunk_size: int = 1024,
    preprocessing_config: dict[str, Any] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Resumable, disk-cached float32 BGE embeddings keyed by full corpus hash + model SHA + config."""
    model_sha = worker.meta["models"]["bge"]["sha256"]
    corpus_sha = compute_corpus_sha256(doc_ids, doc_texts)
    cfg = preprocessing_config or {"strategy": "default", "max_length": 512}
    cache_key = build_embedding_cache_key(
        corpus_sha256=corpus_sha, model_sha256=model_sha, preprocessing_config=cfg
    )

    npy_path = cache_prefix.with_suffix(".npy")
    meta_path = cache_prefix.with_suffix(".meta.json")
    part_dir = cache_prefix.parent / f"{cache_prefix.name}_parts"
    cache_prefix.parent.mkdir(parents=True, exist_ok=True)

    if npy_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        key_matches = meta.get("cache_key") == cache_key
        if key_matches and meta.get("count") == len(doc_ids):
            mat = np.load(npy_path)
            if mat.shape[0] == len(doc_ids):
                return mat, {
                    "cached": True,
                    "cache_key": cache_key,
                    "build_seconds": 0.0,
                    "original_build_seconds": meta.get("build_seconds"),
                    "shape": list(mat.shape),
                    "disk_bytes": npy_path.stat().st_size,
                }

    part_dir.mkdir(parents=True, exist_ok=True)
    t0 = perf_counter()
    parts: list[np.ndarray] = []
    total = len(doc_ids)
    for start in range(0, total, chunk_size):
        end = min(total, start + chunk_size)
        pfile = part_dir / f"part_{cache_key[:12]}_{start:06d}_{end:06d}.npy"
        if pfile.exists():
            arr = np.load(pfile)
            if arr.shape[0] == (end - start):
                parts.append(arr)
                continue
        arr = worker.embed_batch(doc_texts[start:end])
        np.save(pfile, arr)
        parts.append(arr)
        if (end % (chunk_size * 4) == 0) or end == total:
            print(f"[embed] {cache_prefix.name}: {end}/{total} ({perf_counter() - t0:.1f}s)", flush=True)

    mat = np.vstack(parts).astype(np.float32)
    np.save(npy_path, mat)
    elapsed = round(perf_counter() - t0, 2)
    meta = {
        "cache_key": cache_key,
        "corpus_sha256": corpus_sha,
        "model_sha256": model_sha,
        "preprocessing_config": cfg,
        "count": len(doc_ids),
        "dim": int(mat.shape[1]),
        "build_seconds": elapsed,
        "model": worker.meta["models"]["bge"],
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return mat, {
        "cached": False,
        "cache_key": cache_key,
        "build_seconds": elapsed,
        "shape": list(mat.shape),
        "disk_bytes": npy_path.stat().st_size,
    }


def dense_search(
    query_vec: np.ndarray,
    matrix: np.ndarray,
    doc_ids: list[str],
    top_k: int = 50,
    exclude_ids: set[str] | None = None,
) -> list[tuple[str, float]]:
    scores = matrix @ query_vec
    fetch_k = min(len(doc_ids), top_k + (len(exclude_ids) if exclude_ids else 0) + 10)
    if fetch_k >= len(doc_ids):
        top_idx = np.argsort(-scores)
    else:
        part_idx = np.argpartition(-scores, fetch_k - 1)[:fetch_k]
        top_idx = part_idx[np.argsort(-scores[part_idx])]
    out: list[tuple[str, float]] = []
    for idx in top_idx:
        did = doc_ids[int(idx)]
        if exclude_ids and did in exclude_ids:
            continue
        out.append((did, float(scores[int(idx)])))
        if len(out) >= top_k:
            break
    return out


def rrf_fuse(
    ranked_lists: list[list[tuple[str, float]]], rrf_k: int = 60, top_k: int = 20
) -> list[tuple[str, float]]:
    scores: dict[str, float] = defaultdict(float)
    for rlist in ranked_lists:
        for rank, (doc_id, _) in enumerate(rlist, start=1):
            scores[doc_id] += 1.0 / (rrf_k + rank)
    ranked = sorted(scores.items(), key=lambda x: (-x[1], x[0]))
    return ranked[:top_k]


def compute_rank_metrics(ranked_ids: list[str], gold_ids: set[str]) -> dict[str, Any]:
    if not gold_ids:
        return {}
    first_rank = next((i for i, d in enumerate(ranked_ids, start=1) if d in gold_ids), None)
    top5 = set(ranked_ids[:5])
    top10 = set(ranked_ids[:10])
    return {
        "first_rank": first_rank,
        "recall_at_5": len(top5 & gold_ids) / len(gold_ids),
        "recall_at_10": len(top10 & gold_ids) / len(gold_ids),
        "mrr_at_10": (1.0 / first_rank) if (first_rank is not None and first_rank <= 10) else 0.0,
    }


def compute_transitions(
    base_rows: list[dict[str, Any]],
    target_rows: list[dict[str, Any]],
    metric_key: str = "recall_at_10",
    threshold: float = 1.0,
) -> dict[str, Any]:
    b_map = {r["id"]: r for r in base_rows if metric_key in r}
    t_map = {r["id"]: r for r in target_rows if metric_key in r}
    improved: list[dict[str, Any]] = []
    regressed: list[dict[str, Any]] = []
    for qid, br in b_map.items():
        if qid not in t_map:
            continue
        tr = t_map[qid]
        b_ok = br[metric_key] >= threshold
        t_ok = tr[metric_key] >= threshold
        if not b_ok and t_ok:
            improved.append({"id": qid, "base_rank": br.get("first_rank"), "target_rank": tr.get("first_rank")})
        elif b_ok and not t_ok:
            regressed.append({"id": qid, "base_rank": br.get("first_rank"), "target_rank": tr.get("first_rank")})
    return {
        "improved_count": len(improved),
        "regressed_count": len(regressed),
        "net_delta": len(improved) - len(regressed),
        "improved_sample": improved[:10],
        "regressed_sample": regressed[:10],
    }


def evaluate_extractive_answer(
    question: str, top_docs: list[tuple[str, str, float]], max_passage_chars: int = 2000
) -> dict[str, Any]:
    """Evaluate refusal vs answered using the repo's exact select_local_evidence extractor."""
    ev_inputs = [
        EvidenceText(text[:max_passage_chars], None, dense_s)
        for _, text, dense_s in top_docs
    ]
    selected = select_local_evidence(question, ev_inputs, limit=3)
    if not selected:
        return {"refused": True, "cited_doc_ids": []}
    cited = [top_docs[idx][0] for idx, _ in selected]
    return {"refused": False, "cited_doc_ids": cited}
