#!/usr/bin/env python3
"""Paired end-to-end Agentic RAG evaluation across retrieval/reranking arms.

Evaluates the EXACT same 357 cases (plus an optional frozen synthetic paired suite)
through the SAME FastAPI Agentic API (/agent/ask/agentic), same corpus, ACLs,
versions, and LocalExtractiveLLM, WITHOUT modifying any production code or raw data.

Arms:
  1. bm25_only
  2. hash_hybrid (local-hash-384-v1 + BM25 RRF)
  3. hash_hybrid_rerank (local-hash-384-v1 + BM25 RRF + verified local MiniLM-L6-v2)
  4. bge_hybrid (verified local BAAI/bge-small-en-v1.5 + BM25 RRF)
  5. bge_hybrid_rerank (verified local BAAI/bge-small-en-v1.5 + BM25 RRF + verified local MiniLM-L6-v2)
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import subprocess
import sys
import tempfile
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.public_rag import eval_paths as paths

# Configure isolated in-memory environment before importing app modules
os.environ.update({
    "DATABASE_URL": "sqlite+aiosqlite:///:memory:",
    "ENVIRONMENT": "development",
    "ACCESS_TOKEN_SECRET_KEY": "evaluation-only-access",
    "REFRESH_TOKEN_SECRET_KEY": "evaluation-only-refresh",
    "RESET_PASSWORD_TOKEN_SECRET": "evaluation-only-reset",
    "VERIFICATION_TOKEN_SECRET": "evaluation-only-verify",
    "SEMANTIC_CACHE_ENABLED": "false",
    "QUERY_REFINEMENT_ENABLED": "false",
    "AGENTIC_MAX_RETRIEVAL_ATTEMPTS": "2",
})

from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from eval.run_local_evaluation import (
    CANDIDATE_K,
    CASES,
    CORPUS,
    DATA,
    EXTRA_CASES,
    EXTRA_CORPUS,
    HARD_CASES,
    HARD_CORPUS,
    HOLDOUT_CASES,
    HOLDOUT_CORPUS,
    PRODUCT,
    RRF_K,
    TOP_K,
    build_app,
    build_corpus,
    load_jsonl,
    score_response,
    seed_access_data,
)
from src.infrastructure.database import Base
from src.infrastructure.keyword import SQLiteBM25Index
from src.infrastructure.llm.local_embeddings import LocalHashEmbeddingProvider
from src.infrastructure.llm.local_llm import LocalExtractiveLLM
from src.infrastructure.vector_db.chroma_vectorstore import ChromaVectorStore
from src.modules.access.models import KnowledgeSpace, KnowledgeSpaceMember
from src.modules.access.service import PermissionService
from src.modules.documents.models import Document
from src.modules.users.models import User
from src.rag.embeddings.interface import EmbeddingProvider
from src.rag.models import RetrievedChunk
from src.rag.pipeline.services import RAGRetrievalService
from src.rag.reranker.interface import Reranker

ROOT = Path(__file__).resolve().parents[1]


class OfflineWorkerClient:
    """Talks to eval/offline_model_worker.py running in a separate Python process."""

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
        ready_line = self._proc.stdout.readline()
        if not ready_line:
            err = self._proc.stderr.read() if self._proc.stderr else ""
            raise RuntimeError(f"Offline worker failed to start: {err}")
        self.meta = json.loads(ready_line)
        if not self.meta.get("ready"):
            raise RuntimeError(f"Offline worker not ready: {self.meta}")
        self._query_cache: dict[str, list[float]] = {}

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

    def embed_docs(self, texts: list[str]) -> list[list[float]]:
        return self._call({"op": "embed_docs", "texts": texts})["vectors"]

    def embed_query(self, text: str) -> list[float]:
        if text not in self._query_cache:
            self._query_cache[text] = self._call({"op": "embed_query", "text": text})["vector"]
        return self._query_cache[text]

    def rerank(self, query: str, texts: list[str]) -> list[float]:
        return self._call({"op": "rerank", "query": query, "texts": texts})["scores"]

    def close(self) -> None:
        try:
            if self._proc.stdin:
                self._proc.stdin.write(json.dumps({"op": "quit"}) + "\n")
                self._proc.stdin.flush()
            self._proc.wait(timeout=5)
        except Exception:
            self._proc.kill()


class SubprocessBGEEmbeddingProvider(EmbeddingProvider):
    def __init__(self, worker: OfflineWorkerClient) -> None:
        self._worker = worker

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return await asyncio.to_thread(self._worker.embed_docs, texts)

    async def embed_query(self, text: str) -> list[float]:
        return await asyncio.to_thread(self._worker.embed_query, text)


class SubprocessCrossEncoderReranker(Reranker):
    def __init__(self, worker: OfflineWorkerClient, model_id: str) -> None:
        self._worker = worker
        self._model_id = model_id

    @property
    def model_name(self) -> str:
        return self._model_id

    async def rerank(
        self, *, query: str, chunks: list[RetrievedChunk], top_n: int
    ) -> list[RetrievedChunk]:
        if not chunks:
            return []
        scores = await asyncio.to_thread(
            self._worker.rerank, query, [c.text for c in chunks]
        )
        ranked = sorted(zip(chunks, scores, strict=True), key=lambda x: float(x[1]), reverse=True)
        return [
            RetrievedChunk(
                doc_id=c.doc_id, chunk_id=c.chunk_id, source=c.source, text=c.text,
                score=float(s), page_number=c.page_number, document_type=c.document_type,
                product_name=c.product_name, product_version=c.product_version,
                department=c.department, knowledge_space_id=c.knowledge_space_id,
                visibility=c.visibility, retrieval_sources=c.retrieval_sources,
                raw_scores={**(c.raw_scores or {}), "rerank": float(s)},
            )
            for c, s in ranked[: min(top_n, len(ranked))]
        ]


class TracingVectorStoreProxy:
    def __init__(self, inner: Any, recorder: list[dict[str, Any]]) -> None:
        self._inner = inner
        self._recorder = recorder

    async def similarity_search(self, **kwargs: Any) -> list[RetrievedChunk]:
        res = await self._inner.similarity_search(**kwargs)
        if self._recorder:
            self._recorder[-1]["dense_candidates"] = [(c.doc_id, c.chunk_id) for c in res]
        return res

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class TracingKeywordIndexProxy:
    def __init__(self, inner: Any, recorder: list[dict[str, Any]]) -> None:
        self._inner = inner
        self._recorder = recorder

    async def search(self, **kwargs: Any) -> list[RetrievedChunk]:
        res = await self._inner.search(**kwargs)
        if self._recorder:
            self._recorder[-1]["bm25_candidates"] = [(c.doc_id, c.chunk_id) for c in res]
        return res

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class TracingRAGRetrievalService(RAGRetrievalService):
    """Captures exact per-attempt API retrieval traces without modifying production code."""

    def __init__(self, **kwargs: Any) -> None:
        self.active_trace: list[dict[str, Any]] = []
        kwargs["vector_store"] = TracingVectorStoreProxy(kwargs["vector_store"], self.active_trace)
        if kwargs.get("keyword_index") is not None:
            kwargs["keyword_index"] = TracingKeywordIndexProxy(kwargs["keyword_index"], self.active_trace)
        super().__init__(**kwargs)

    def reset_trace(self) -> None:
        self.active_trace.clear()

    async def retrieve(self, **kwargs: Any) -> list[RetrievedChunk]:
        entry: dict[str, Any] = {
            "attempt": len(self.active_trace) + 1,
            "query": kwargs.get("query", ""),
            "top_k": kwargs.get("top_k"),
            "dense_candidates": [],
            "bm25_candidates": [],
            "returned_top_k": [],
        }
        self.active_trace.append(entry)
        res = await super().retrieve(**kwargs)
        entry["returned_top_k"] = [(c.doc_id, c.chunk_id) for c in res]
        pool = []
        seen = set()
        for pair in entry["dense_candidates"] + entry["bm25_candidates"]:
            if pair not in seen:
                seen.add(pair)
                pool.append(pair)
        entry["candidate_pool"] = pool
        return res


def classify_failure(case: dict, record: dict, attempts: list[dict]) -> str:
    if record["out_of_scope_doc_ids"]:
        return "scope_violation"
    if case["expect_access_denial"]:
        return "correct_access_denial" if record.get("correct_access_denial") else "scope_violation"
    if not case["answerable"]:
        return "correct_refusal" if record.get("correct_refusal") else "unanswerable_false_answer"

    # Answerable case
    if record.get("reference_fact_coverage", 0.0) == 1.0 and not record.get("false_refusal"):
        return "complete"

    expected = {(ref["doc_id"], ref["chunk_id"]) for ref in case["evidence"]}
    all_candidates = {tuple(x) for a in attempts for x in a.get("candidate_pool", [])}
    all_returned = {tuple(x) for a in attempts for x in a.get("returned_top_k", [])}

    if not expected.issubset(all_candidates):
        return "candidate_missing"
    if not expected.issubset(all_returned):
        return "ranking_loss"
    if record.get("false_refusal"):
        return "false_refusal_after_retrieval"
    return "incomplete_extraction"


def p95(values: list[float]) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    return round(s[math.ceil(0.95 * len(s)) - 1], 2)


def summarize_group(rows: list[dict]) -> dict[str, Any]:
    ans = [r for r in rows if r["answerable"] and not r["expect_access_denial"]]
    unans = [r for r in rows if not r["answerable"] and not r["expect_access_denial"]]
    acl = [r for r in rows if r["expect_access_denial"]]
    counts = Counter(r["failure_type"] for r in rows)

    # Also compute initial retrieval & any-attempt recall of all gold chunks in returned top_k
    init_all_gold = sum(
        1 for r in ans
        if r["expected_chunks"] and set(map(tuple, r["expected_chunks"])).issubset(
            set(map(tuple, r["attempts"][0]["returned_top_k"])) if r["attempts"] else set()
        )
    )
    any_all_gold = sum(
        1 for r in ans
        if r["expected_chunks"] and set(map(tuple, r["expected_chunks"])).issubset(
            {tuple(x) for a in r["attempts"] for x in a["returned_top_k"]}
        )
    )
    return {
        "total_cases": len(rows),
        "answerable_n": len(ans),
        "unanswerable_n": len(unans),
        "access_denial_n": len(acl),
        "complete_grounded_n": counts["complete"],
        "complete_grounded_rate": round(counts["complete"] / len(ans), 4) if ans else None,
        "macro_fact_coverage": round(sum(r.get("reference_fact_coverage", 0.0) for r in ans) / len(ans), 4) if ans else None,
        "initial_retrieval_all_gold_n": init_all_gold,
        "any_attempt_all_gold_n": any_all_gold,
        "retried_cases_n": sum(1 for r in rows if len(r["attempts"]) > 1),
        "false_refusal_total_n": sum(1 for r in ans if r.get("false_refusal")),
        "failure_breakdown": {
            "candidate_missing": counts["candidate_missing"],
            "ranking_loss": counts["ranking_loss"],
            "incomplete_extraction": counts["incomplete_extraction"],
            "false_refusal_after_retrieval": counts["false_refusal_after_retrieval"],
            "unanswerable_false_answer": counts["unanswerable_false_answer"],
            "scope_violation": counts["scope_violation"],
        },
        "correct_refusal_n": counts["correct_refusal"],
        "correct_access_denial_n": counts["correct_access_denial"],
        "p95_ms": p95([r["elapsed_ms"] for r in rows]),
    }


async def run_suite_arm(
    arm_name: str,
    cases: list[dict],
    retrieval: TracingRAGRetrievalService,
    embeddings: EmbeddingProvider,
    llm: LocalExtractiveLLM,
    sessions: Any,
    users: dict[str, User],
    scopes: dict[tuple[str, str], tuple[str, ...]],
) -> list[dict[str, Any]]:
    app = build_app(sessions, users, retrieval, embeddings, llm)
    rows: list[dict[str, Any]] = []
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://evaluation") as client:
        # Warmup
        first = cases[0]
        retrieval.reset_trace()
        await client.post(
            "/agent/ask/agentic",
            headers={"x-eval-actor": first["actor"]},
            json={
                "question": first["question"],
                "product_name": PRODUCT,
                "product_version": first["version"],
                **({"doc_id": first["single_doc_id"]} if first.get("single_doc_id") else {}),
            },
        )
        for case in cases:
            visible = set(scopes[case["actor"], case["version"]])
            scope = case.get("single_doc_id")
            payload: dict[str, Any] = {
                "question": case["question"],
                "product_name": PRODUCT,
                "product_version": case["version"],
            }
            if scope is not None:
                payload["doc_id"] = scope
                visible &= {scope}
            retrieval.reset_trace()
            t0 = perf_counter()
            response = await client.post(
                "/agent/ask/agentic", json=payload, headers={"x-eval-actor": case["actor"]}
            )
            elapsed_ms = round((perf_counter() - t0) * 1000.0, 2)
            if response.status_code != 404:
                response.raise_for_status()
            body = response.json()
            scored = score_response(case, response.status_code, body)
            attempts = [
                {
                    "attempt": a["attempt"],
                    "query": a["query"],
                    "candidate_pool": [list(x) for x in a["candidate_pool"]],
                    "returned_top_k": [list(x) for x in a["returned_top_k"]],
                }
                for a in retrieval.active_trace
            ]
            out_of_scope = sorted({doc for doc, _ in scored["citation_ids"]} - visible)
            # Also check forbidden docs explicitly
            forbidden = set(case.get("forbidden_doc_ids", []))
            if forbidden:
                leaked = sorted({doc for doc, _ in scored["citation_ids"]} & forbidden)
                out_of_scope = sorted(set(out_of_scope) | set(leaked))
            row = {
                "id": case["id"],
                "arm": arm_name,
                "category": case.get("category", case.get("group", "unknown")),
                "group": case.get("group"),
                "pair_id": case.get("pair_id"),
                "style": case.get("style"),
                "synthetic": bool(case.get("synthetic", False)),
                "actor": case["actor"],
                "version": case["version"],
                "question": case["question"],
                "answerable": case["answerable"],
                "expect_access_denial": case["expect_access_denial"],
                "expected_chunks": sorted({(r["doc_id"], r["chunk_id"]) for r in case["evidence"]}),
                "expected_quotes": [r["quote"] for r in case["evidence"]],
                "elapsed_ms": elapsed_ms,
                "http_status": response.status_code,
                "api_retrieval_attempts": body.get("retrieval_attempts"),
                "api_failure_reason": body.get("failure_reason"),
                "attempts": attempts,
                "final_context_ids": [list(x) for x in scored["citation_ids"]],
                "out_of_scope_doc_ids": out_of_scope,
                **scored,
            }
            row["citation_ids"] = [list(x) for x in scored["citation_ids"]]
            row["expected_chunks"] = [list(x) for x in row["expected_chunks"]]
            row["failure_type"] = classify_failure(case, row, attempts)
            rows.append(row)
    return rows


def compute_transitions(base_rows: list[dict], target_rows: list[dict]) -> dict[str, Any]:
    b_map = {r["id"]: r for r in base_rows}
    t_map = {r["id"]: r for r in target_rows}
    improved = []
    regressed = []
    for cid, br in b_map.items():
        if not br["answerable"] or br["expect_access_denial"]:
            continue
        tr = t_map[cid]
        b_ok = br["failure_type"] == "complete"
        t_ok = tr["failure_type"] == "complete"
        if not b_ok and t_ok:
            improved.append({"id": cid, "category": br["category"], "from": br["failure_type"], "to": tr["failure_type"]})
        elif b_ok and not t_ok:
            regressed.append({"id": cid, "category": br["category"], "from": br["failure_type"], "to": tr["failure_type"]})
    return {
        "improved_count": len(improved),
        "regressed_count": len(regressed),
        "net_delta": len(improved) - len(regressed),
        "improved_paraphrase": sum(1 for x in improved if "paraphrase" in x["category"]),
        "regressed_paraphrase": sum(1 for x in regressed if "paraphrase" in x["category"]),
        "improved_ids": improved,
        "regressed_ids": regressed,
    }


async def main_async(args: argparse.Namespace) -> None:
    corpus_paths = (CORPUS, EXTRA_CORPUS, HARD_CORPUS, HOLDOUT_CORPUS, DATA / "support-corpus-validation.jsonl")
    case_paths = (CASES, EXTRA_CASES, HARD_CASES, HOLDOUT_CASES, DATA / "support-eval-validation.jsonl")
    documents = [row for p in corpus_paths for row in load_jsonl(p)]
    cases = [row for p in case_paths for row in load_jsonl(p)]
    reviews = json.loads((ROOT / "eval" / "reviewed_labels.json").read_text(encoding="utf-8"))
    for case in cases:
        if case["id"] in reviews:
            case.update(answerable=True, evidence=reviews[case["id"]]["evidence"])
    chunks = build_corpus(documents, cases)

    synthetic_cases = load_jsonl(args.synthetic_suite) if args.synthetic_suite and args.synthetic_suite.exists() else []
    # Validate synthetic evidence quotes against corpus
    chunk_texts = {(c.doc_id, c.chunk_id): c.text for c in chunks}
    for sc in synthetic_cases:
        for ref in sc["evidence"]:
            key = (ref["doc_id"], ref["chunk_id"])
            if key not in chunk_texts or ref["quote"] not in chunk_texts[key]:
                raise ValueError(f"Invalid synthetic evidence in {sc['id']}: {key} -> {ref['quote']}")

    worker = OfflineWorkerClient(python_bin=args.ml_python)
    llm = LocalExtractiveLLM()
    hash_emb = LocalHashEmbeddingProvider()
    bge_emb = SubprocessBGEEmbeddingProvider(worker)
    ce_reranker = SubprocessCrossEncoderReranker(
        worker, model_id="cross-encoder/ms-marco-MiniLM-L6-v2@233902d25c440f23af6f7d6e94d2946bac0bee0a"
    )

    with tempfile.TemporaryDirectory(prefix="paired-agentic-eval-") as tmp:
        tdir = Path(tmp)
        keyword = SQLiteBM25Index(database_path=str(tdir / "bm25.db"))
        await keyword.upsert_chunks(chunks=chunks)

        vec_hash = ChromaVectorStore(persist_dir=str(tdir / "chroma_hash"), collection_name="eval_hash")
        await vec_hash.upsert_chunks(
            chunks=chunks, embeddings=await hash_emb.embed_documents([c.text for c in chunks])
        )

        vec_bge = ChromaVectorStore(persist_dir=str(tdir / "chroma_bge"), collection_name="eval_bge")
        await vec_bge.upsert_chunks(
            chunks=chunks, embeddings=await bge_emb.embed_documents([c.text for c in chunks])
        )

        engine = create_async_engine(f"sqlite+aiosqlite:///{tdir / 'access.db'}")
        sessions = async_sessionmaker(engine, expire_on_commit=False)
        try:
            tables = [
                Base.metadata.tables[m.__tablename__]
                for m in (User, KnowledgeSpace, KnowledgeSpaceMember, Document)
            ]
            async with engine.begin() as conn:
                await conn.run_sync(Base.metadata.create_all, tables=tables)
            async with sessions() as session:
                users = await seed_access_data(session, documents)
                perms = PermissionService(session)
                all_pairs = {(c["actor"], c["version"]) for c in cases + synthetic_cases}
                scopes = {
                    (actor, ver): await perms.allowed_document_ids(
                        user=users[actor], product_name=PRODUCT, product_version=ver
                    )
                    for actor, ver in all_pairs
                }

            arm_configs: list[tuple[str, EmbeddingProvider, ChromaVectorStore, bool, bool, Reranker | None]] = [
                ("bm25_only", hash_emb, vec_hash, False, True, None),
                ("hash_hybrid", hash_emb, vec_hash, True, True, None),
                ("hash_hybrid_rerank", hash_emb, vec_hash, True, True, ce_reranker),
                ("bge_hybrid", bge_emb, vec_bge, True, True, None),
                ("bge_hybrid_rerank", bge_emb, vec_bge, True, True, ce_reranker),
            ]

            results_357: dict[str, list[dict]] = {}
            results_syn: dict[str, list[dict]] = {}

            for arm_name, emb, vec, dense_on, bm25_on, ranker in arm_configs:
                print(f"[eval] Running arm={arm_name} on 357 cases...", flush=True)
                svc = TracingRAGRetrievalService(
                    embedding_provider=emb,
                    vector_store=vec,
                    keyword_index=keyword,
                    default_top_k=TOP_K,
                    prefetch_k=CANDIDATE_K,
                    dense_fetch_k=CANDIDATE_K,
                    bm25_fetch_k=CANDIDATE_K,
                    candidate_k=CANDIDATE_K,
                    rrf_k=RRF_K,
                    dense_enabled=dense_on,
                    bm25_enabled=bm25_on,
                    reranker=ranker,
                    reranker_fail_open=False,
                )
                results_357[arm_name] = await run_suite_arm(
                    arm_name, cases, svc, emb, llm, sessions, users, scopes
                )
                if synthetic_cases:
                    print(f"[eval] Running arm={arm_name} on {len(synthetic_cases)} synthetic paired cases...", flush=True)
                    results_syn[arm_name] = await run_suite_arm(
                        arm_name, synthetic_cases, svc, emb, llm, sessions, users, scopes
                    )
        finally:
            await engine.dispose()
            worker.close()

    # Summaries & transitions
    summary_357: dict[str, Any] = {}
    for arm, rows in results_357.items():
        para = [r for r in rows if "paraphrase" in r["category"]]
        rest = [r for r in rows if "paraphrase" not in r["category"]]
        summary_357[arm] = {
            "all_357": summarize_group(rows),
            "paraphrase_44": summarize_group(para),
            "remaining_313": summarize_group(rest),
        }

    transitions_357 = {
        "hash_hybrid_to_bm25_only": compute_transitions(results_357["hash_hybrid"], results_357["bm25_only"]),
        "hash_hybrid_to_hash_hybrid_rerank": compute_transitions(results_357["hash_hybrid"], results_357["hash_hybrid_rerank"]),
        "hash_hybrid_to_bge_hybrid": compute_transitions(results_357["hash_hybrid"], results_357["bge_hybrid"]),
        "hash_hybrid_to_bge_hybrid_rerank": compute_transitions(results_357["hash_hybrid"], results_357["bge_hybrid_rerank"]),
        "bge_hybrid_to_bge_hybrid_rerank": compute_transitions(results_357["bge_hybrid"], results_357["bge_hybrid_rerank"]),
        "bm25_only_to_bge_hybrid": compute_transitions(results_357["bm25_only"], results_357["bge_hybrid"]),
        "bm25_only_to_bge_hybrid_rerank": compute_transitions(results_357["bm25_only"], results_357["bge_hybrid_rerank"]),
    }

    summary_syn: dict[str, Any] = {}
    for arm, rows in results_syn.items():
        by_group: dict[str, Any] = {"all": summarize_group(rows)}
        for g in ("colloquial_vs_formal", "version_switch", "acl_isolation", "unanswerable_near_neighbor"):
            sub = [r for r in rows if r.get("group") == g]
            if sub:
                by_group[g] = summarize_group(sub)
        for st in ("formal", "colloquial"):
            sub = [r for r in rows if r.get("style") == st]
            if sub:
                by_group[f"style_{st}"] = summarize_group(sub)
        summary_syn[arm] = by_group

    args.out_dir.mkdir(parents=True, exist_ok=True)
    meta_out = {
        "generated_at": datetime.now(UTC).isoformat(),
        "corpus_documents": len(documents),
        "corpus_chunks": len(chunks),
        "main_cases": len(cases),
        "synthetic_cases": len(synthetic_cases),
        "verified_local_models": worker.meta["models"],
        "summary_357": summary_357,
        "transitions_357_counts": {
            k: {mk: mv for mk, mv in v.items() if not mk.endswith("_ids")}
            for k, v in transitions_357.items()
        },
        "summary_synthetic": summary_syn,
    }
    (args.out_dir / "paired_summary.json").write_text(
        json.dumps(meta_out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (args.out_dir / "transitions_357.json").write_text(
        json.dumps(transitions_357, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    for arm, rows in results_357.items():
        (args.out_dir / f"cases_357_{arm}.json").write_text(
            json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    if results_syn:
        (args.out_dir / "cases_synthetic_all_arms.json").write_text(
            json.dumps(results_syn, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    print(json.dumps(meta_out["summary_357"], ensure_ascii=False, indent=2))
    print("TRANSITIONS:", json.dumps(meta_out["transitions_357_counts"], ensure_ascii=False, indent=2))
    if summary_syn:
        print("SYNTHETIC:", json.dumps({k: v["all"] for k, v in summary_syn.items()}, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Paired end-to-end Agentic RAG evaluation")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=paths.REPORTS / "enterprise" / "diagnosis/experiment",
    )
    parser.add_argument(
        "--synthetic-suite",
        type=Path,
        default=paths.REPORTS / "enterprise" / "diagnosis/experiment/synthetic_paired_scenarios.jsonl",
    )
    parser.add_argument("--ml-python", default=None)
    args = parser.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
