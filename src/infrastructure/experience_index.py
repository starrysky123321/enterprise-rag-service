"""PostgreSQL pgvector persistence and scoped retrieval for historical ticket experiences."""

from __future__ import annotations

import hashlib
import math
import re
from typing import Any

import asyncpg

_MODEL_NAME_RE = re.compile(r"^[A-Za-z0-9._:/-]+$")
_VALID_ITERATIVE_SCAN_MODES = frozenset({"off", "relaxed_order", "strict_order"})
_HNSW_MAX_DIMENSIONS = 2000


class ModelMismatchError(ValueError):
    pass


def _hnsw_index_name(model: str, dim: int) -> str:
    digest = hashlib.sha256(f"{model}:{dim}".encode()).hexdigest()[:16]
    return f"experience_dense_hnsw_{dim}_{digest}"


def _vector(values: list[float]) -> str:
    return "[" + ",".join(f"{float(v):.8f}" for v in values) + "]"


def _unit(values: list[float]) -> list[float]:
    length = math.hypot(*values)
    if not length or not math.isfinite(length):
        raise ValueError("invalid embedding vector")
    return [float(x) / length for x in values]


def _require_non_blank(value: str | None, field_name: str) -> str:
    if value is None or not value.strip():
        raise ValueError(f"{field_name} must not be empty")
    return value.strip()


async def initialize_experience_index(pool: asyncpg.Pool) -> None:
    async with pool.acquire() as connection, connection.transaction():
        await connection.execute("SELECT pg_advisory_xact_lock(846201540)")
        if not await connection.fetchval("SELECT EXISTS (SELECT FROM pg_extension WHERE extname = 'vector')"):
            await connection.execute("CREATE EXTENSION IF NOT EXISTS vector")
        if not await connection.fetchval("SELECT to_regnamespace('knowledge_search') IS NOT NULL"):
            await connection.execute("CREATE SCHEMA IF NOT EXISTS knowledge_search")
        await connection.execute("""
            CREATE TABLE IF NOT EXISTS knowledge_search.experience_vectors (
                model text NOT NULL,
                ticket_id bigint NOT NULL,
                workspace_id text NOT NULL,
                product text NOT NULL,
                product_version text NOT NULL,
                business_version integer NOT NULL,
                solution_revision integer NOT NULL DEFAULT 0,
                active boolean NOT NULL DEFAULT true,
                embedding vector,
                updated_at timestamptz NOT NULL DEFAULT now(),
                PRIMARY KEY (model, ticket_id)
            );
            CREATE INDEX IF NOT EXISTS experience_vectors_scope_active
                ON knowledge_search.experience_vectors (model, workspace_id, product, product_version, ticket_id)
                WHERE active = true AND embedding IS NOT NULL;
        """)


async def _lock_experience(connection: asyncpg.Connection, model: str, ticket_id: int) -> None:
    await connection.execute(
        "SELECT pg_advisory_xact_lock(hashtextextended($1, 918273645))",
        f"{model}:{ticket_id}",
    )


class ExperienceVectorStore:
    def __init__(
        self,
        pool: asyncpg.Pool,
        model_name: str,
        *,
        hnsw_enabled: bool = True,
        hnsw_ef_search: int = 64,
        hnsw_iterative_scan: str = "relaxed_order",
        supports_iterative_scan: bool = False,
    ) -> None:
        if not model_name or not _MODEL_NAME_RE.fullmatch(model_name):
            raise ValueError("Invalid experience index model name")
        if hnsw_iterative_scan not in _VALID_ITERATIVE_SCAN_MODES:
            raise ValueError("Invalid HNSW iterative scan mode")
        self._pool = pool
        self._model = model_name
        self._hnsw_enabled = hnsw_enabled
        self._hnsw_ef_search = max(1, int(hnsw_ef_search))
        self._hnsw_iterative_scan = hnsw_iterative_scan
        self._supports_iterative_scan = supports_iterative_scan
        self._indexed_dims: set[int] = set()

    @property
    def model_name(self) -> str:
        return self._model

    async def _ensure_hnsw_index(self, connection: asyncpg.Connection, dim: int) -> None:
        if not self._hnsw_enabled or dim <= 0 or dim > _HNSW_MAX_DIMENSIONS or dim in self._indexed_dims:
            return
        idx_name = _hnsw_index_name(self._model, dim)
        model_lit = self._model.replace("'", "''")
        await connection.execute(f"""
            CREATE INDEX IF NOT EXISTS {idx_name}
            ON knowledge_search.experience_vectors
            USING hnsw ((embedding::vector({dim})) vector_cosine_ops)
            WHERE model = '{model_lit}' AND active = true AND embedding IS NOT NULL
        """)
        self._indexed_dims.add(dim)

    async def upsert(
        self,
        *,
        ticket_id: int,
        workspace_id: str,
        product: str,
        product_version: str,
        business_version: int,
        solution_revision: int,
        embedding: list[float],
    ) -> dict[str, Any]:
        if ticket_id <= 0:
            raise ValueError("ticket_id must be positive")
        if business_version < 0 or solution_revision < 0:
            raise ValueError("versions must be non-negative")
        ws = _require_non_blank(workspace_id, "workspace_id")
        prod = _require_non_blank(product, "product")
        prod_ver = _require_non_blank(product_version, "product_version")
        norm = _unit(embedding)
        vec_lit = _vector(norm)

        async with self._pool.acquire() as connection, connection.transaction():
            await _lock_experience(connection, self._model, ticket_id)
            row = await connection.fetchrow(
                """
                SELECT business_version, active
                FROM knowledge_search.experience_vectors
                WHERE model = $1 AND ticket_id = $2
                """,
                self._model,
                ticket_id,
            )
            if row is not None:
                existing_bv = int(row["business_version"])
                if existing_bv > business_version:
                    return {
                        "status": "stale",
                        "applied": False,
                        "businessVersion": existing_bv,
                        "model": self._model,
                    }
                if existing_bv == business_version:
                    return {
                        "status": "duplicate" if row["active"] else "stale",
                        "applied": False,
                        "businessVersion": existing_bv,
                        "model": self._model,
                    }

            await connection.execute(
                """
                INSERT INTO knowledge_search.experience_vectors (
                    model, ticket_id, workspace_id, product, product_version,
                    business_version, solution_revision, active, embedding, updated_at
                )
                VALUES ($1, $2, $3, $4, $5, $6, $7, true, $8::text::vector, now())
                ON CONFLICT (model, ticket_id) DO UPDATE SET
                    workspace_id = EXCLUDED.workspace_id,
                    product = EXCLUDED.product,
                    product_version = EXCLUDED.product_version,
                    business_version = EXCLUDED.business_version,
                    solution_revision = EXCLUDED.solution_revision,
                    active = true,
                    embedding = EXCLUDED.embedding,
                    updated_at = now()
                WHERE knowledge_search.experience_vectors.business_version < EXCLUDED.business_version
                """,
                self._model,
                ticket_id,
                ws,
                prod,
                prod_ver,
                business_version,
                solution_revision,
                vec_lit,
            )
            await self._ensure_hnsw_index(connection, len(norm))
            return {
                "status": "applied",
                "applied": True,
                "businessVersion": business_version,
                "model": self._model,
            }

    async def delete(
        self,
        *,
        ticket_id: int,
        business_version: int,
        solution_revision: int = 0,
        workspace_id: str | None = None,
        product: str | None = None,
        product_version: str | None = None,
    ) -> dict[str, Any]:
        if ticket_id <= 0:
            raise ValueError("ticket_id must be positive")
        if business_version < 0 or solution_revision < 0:
            raise ValueError("versions must be non-negative")
        ws = (workspace_id or "").strip()
        prod = (product or "").strip()
        prod_ver = (product_version or "").strip()

        async with self._pool.acquire() as connection, connection.transaction():
            await _lock_experience(connection, self._model, ticket_id)
            row = await connection.fetchrow(
                """
                SELECT business_version, active, workspace_id, product, product_version
                FROM knowledge_search.experience_vectors
                WHERE model = $1 AND ticket_id = $2
                """,
                self._model,
                ticket_id,
            )
            if row is not None:
                existing_bv = int(row["business_version"])
                if existing_bv > business_version:
                    return {
                        "status": "stale",
                        "applied": False,
                        "businessVersion": existing_bv,
                        "model": self._model,
                    }
                if existing_bv == business_version and not row["active"]:
                    return {
                        "status": "duplicate",
                        "applied": False,
                        "businessVersion": existing_bv,
                        "model": self._model,
                    }
                ws = ws or row["workspace_id"]
                prod = prod or row["product"]
                prod_ver = prod_ver or row["product_version"]

            await connection.execute(
                """
                INSERT INTO knowledge_search.experience_vectors (
                    model, ticket_id, workspace_id, product, product_version,
                    business_version, solution_revision, active, embedding, updated_at
                )
                VALUES ($1, $2, $3, $4, $5, $6, $7, false, NULL, now())
                ON CONFLICT (model, ticket_id) DO UPDATE SET
                    workspace_id = CASE WHEN EXCLUDED.workspace_id <> '' THEN EXCLUDED.workspace_id ELSE knowledge_search.experience_vectors.workspace_id END,
                    product = CASE WHEN EXCLUDED.product <> '' THEN EXCLUDED.product ELSE knowledge_search.experience_vectors.product END,
                    product_version = CASE WHEN EXCLUDED.product_version <> '' THEN EXCLUDED.product_version ELSE knowledge_search.experience_vectors.product_version END,
                    business_version = EXCLUDED.business_version,
                    solution_revision = EXCLUDED.solution_revision,
                    active = false,
                    embedding = NULL,
                    updated_at = now()
                WHERE knowledge_search.experience_vectors.business_version < EXCLUDED.business_version
                   OR (knowledge_search.experience_vectors.business_version = EXCLUDED.business_version
                       AND knowledge_search.experience_vectors.active = true)
                """,
                self._model,
                ticket_id,
                ws,
                prod,
                prod_ver,
                business_version,
                solution_revision,
            )
            return {
                "status": "deleted",
                "applied": True,
                "businessVersion": business_version,
                "model": self._model,
            }

    async def search(
        self,
        *,
        workspace_id: str,
        product: str,
        product_version: str,
        query_embedding: list[float],
        top_k: int = 50,
        exclude_ticket_id: int | None = None,
        expected_model: str | None = None,
    ) -> list[dict[str, Any]]:
        if expected_model is not None and expected_model.strip() and expected_model.strip() != self._model:
            raise ModelMismatchError(
                f"Requested model '{expected_model.strip()}' does not match active index model '{self._model}'"
            )
        ws = _require_non_blank(workspace_id, "workspace_id")
        prod = _require_non_blank(product, "product")
        prod_ver = _require_non_blank(product_version, "product_version")
        limit = max(1, min(200, int(top_k)))
        norm = _unit(query_embedding)
        dim = len(norm)
        vec_lit = _vector(norm)

        async with self._pool.acquire() as connection, connection.transaction():
            exclude_sql = ""
            args: list[Any] = [self._model, ws, prod, prod_ver, vec_lit, limit]
            if exclude_ticket_id is not None and exclude_ticket_id > 0:
                args.append(int(exclude_ticket_id))
                exclude_sql = f" AND ticket_id <> ${len(args)}"

            if (
                self._hnsw_enabled
                and 0 < dim <= _HNSW_MAX_DIMENSIONS
                and self._supports_iterative_scan
            ):
                await self._ensure_hnsw_index(connection, dim)
                await connection.execute(f"SET LOCAL hnsw.ef_search = {self._hnsw_ef_search}")
                if self._hnsw_iterative_scan != "off":
                    await connection.execute(
                        f"SET LOCAL hnsw.iterative_scan = '{self._hnsw_iterative_scan}'"
                    )
                model_lit = self._model.replace("'", "''")
                # Fixed dimension expression allows pgvector partial HNSW index scan with iterative filtering.
                hnsw_args: list[Any] = [ws, prod, prod_ver, vec_lit, limit]
                hnsw_excl = ""
                if exclude_ticket_id is not None and exclude_ticket_id > 0:
                    hnsw_args.append(int(exclude_ticket_id))
                    hnsw_excl = f" AND ticket_id <> ${len(hnsw_args)}"
                rows = await connection.fetch(
                    f"""
                    SELECT ticket_id, solution_revision,
                           1.0 - ((embedding::vector({dim})) <=> $4::text::vector({dim})) AS score
                    FROM knowledge_search.experience_vectors
                    WHERE model = '{model_lit}'
                      AND active = true
                      AND embedding IS NOT NULL
                      AND workspace_id = $1
                      AND product = $2
                      AND product_version = $3
                      {hnsw_excl}
                    ORDER BY (embedding::vector({dim})) <=> $4::text::vector({dim}), ticket_id
                    LIMIT $5
                    """,
                    *hnsw_args,
                )
            else:
                # Exact scoped scan using the partial B-tree index (safe when pgvector lacks iterative_scan).
                rows = await connection.fetch(
                    f"""
                    WITH scoped AS MATERIALIZED (
                        SELECT ticket_id, solution_revision, embedding
                        FROM knowledge_search.experience_vectors
                        WHERE model = $1
                          AND active = true
                          AND embedding IS NOT NULL
                          AND workspace_id = $2
                          AND product = $3
                          AND product_version = $4
                          {exclude_sql}
                    )
                    SELECT ticket_id, solution_revision,
                           1.0 - (embedding <=> $5::text::vector) AS score
                    FROM scoped
                    ORDER BY embedding <=> $5::text::vector, ticket_id
                    LIMIT $6
                    """,
                    *args,
                )

        results: list[dict[str, Any]] = []
        for row in rows:
            raw_score = row["score"]
            if raw_score is None or not math.isfinite(float(raw_score)):
                continue
            clamped = max(-1.0, min(1.0, float(raw_score)))
            results.append({
                "ticketId": int(row["ticket_id"]),
                "solutionRevision": int(row["solution_revision"]),
                "score": clamped,
            })
        return results
