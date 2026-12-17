from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import pytest
from pydantic import ValidationError

from src.infrastructure.experience_index import (
    ExperienceVectorStore,
    ModelMismatchError,
    _hnsw_index_name,
)
from src.rag.retrieval.experience import (
    ExperienceIndexPayload,
    ExperienceSearchPayload,
    resolved_experience_model,
)


class _FakeExpConnection:
    def __init__(self, rows: dict[tuple[str, int], dict] | None = None) -> None:
        self.rows = rows if rows is not None else {}
        self.executed: list[tuple[str, tuple[object, ...]]] = []
        self.fetched: list[tuple[str, tuple[object, ...]]] = []
        self.search_results: list[dict] = []

    @asynccontextmanager
    async def transaction(self):
        yield

    async def execute(self, sql: str, *args):
        self.executed.append((sql, args))
        if "INSERT INTO knowledge_search.experience_vectors" in sql:
            model, ticket_id = args[0], int(args[1])
            ws, prod, prod_ver, bv, rev = args[2], args[3], args[4], int(args[5]), int(args[6])
            is_delete = "false, NULL" in sql
            cur = self.rows.get((model, ticket_id))
            if is_delete:
                if cur is None or cur["business_version"] < bv or (cur["business_version"] == bv and cur["active"]):
                    self.rows[(model, ticket_id)] = {
                        "workspace_id": ws or (cur["workspace_id"] if cur else ""),
                        "product": prod or (cur["product"] if cur else ""),
                        "product_version": prod_ver or (cur["product_version"] if cur else ""),
                        "business_version": bv,
                        "solution_revision": rev,
                        "active": False,
                        "embedding": None,
                    }
            else:
                if cur is None or cur["business_version"] < bv:
                    self.rows[(model, ticket_id)] = {
                        "workspace_id": ws,
                        "product": prod,
                        "product_version": prod_ver,
                        "business_version": bv,
                        "solution_revision": rev,
                        "active": True,
                        "embedding": args[7],
                    }

    async def fetchrow(self, sql: str, *args):
        if "FROM knowledge_search.experience_vectors" in sql:
            model, ticket_id = args[0], int(args[1])
            return self.rows.get((model, ticket_id))
        return None

    async def fetch(self, sql: str, *args):
        self.fetched.append((sql, args))
        return list(self.search_results)


class _FakeExpPool:
    def __init__(self) -> None:
        self.connection = _FakeExpConnection()

    @asynccontextmanager
    async def acquire(self):
        yield self.connection


def test_payload_validation_rejects_sensitive_fields_and_empty_scope():
    with pytest.raises(ValidationError):
        ExperienceIndexPayload(
            ticketId=1,
            businessVersion=2,
            solutionRevision=2,
            operation="UPSERT",
            workspaceId="ws1",
            product="pg",
            productVersion="16",
            text="timeout error",
            solution="secret fix steps",
        )
    with pytest.raises(ValidationError):
        ExperienceIndexPayload(
            ticketId=1,
            businessVersion=2,
            operation="UPSERT",
            workspaceId="  ",
            product="pg",
            productVersion="16",
            text="timeout error",
        )
    with pytest.raises(ValidationError):
        ExperienceSearchPayload(
            workspaceId="",
            product="pg",
            productVersion="16",
            query="timeout",
        )
    del_payload = ExperienceIndexPayload(
        ticketId=9,
        businessVersion=5,
        solutionRevision=3,
        operation="DELETE",
    )
    assert del_payload.operation == "DELETE"
    assert resolved_experience_model("qwen_local", "/models/Qwen3-Embedding-0.6B") == "qwen_local:Qwen3-Embedding-0.6B"


def test_monotonic_version_tombstone_and_idempotency():
    async def _run():
        pool = _FakeExpPool()
        store = ExperienceVectorStore(pool, "qwen_local:Qwen3-Embedding-0.6B", supports_iterative_scan=True)

        # Out-of-order DELETE(v5) before UPSERT(v4) leaves tombstone blocking stale v4
        d5 = await store.delete(ticket_id=101, business_version=5, solution_revision=4)
        assert d5["status"] == "deleted" and d5["applied"] is True

        stale4 = await store.upsert(
            ticket_id=101,
            workspace_id="ws-a",
            product="pg",
            product_version="16",
            business_version=4,
            solution_revision=4,
            embedding=[1.0, 0.0, 0.0],
        )
        assert stale4["status"] == "stale" and stale4["applied"] is False

        # Reconfirm at higher businessVersion=8 succeeds and creates partial HNSW index once per dim
        u8 = await store.upsert(
            ticket_id=101,
            workspace_id="ws-a",
            product="pg",
            product_version="16",
            business_version=8,
            solution_revision=8,
            embedding=[3.0, 4.0, 0.0],
        )
        assert u8["status"] == "applied" and u8["applied"] is True
        dup8 = await store.upsert(
            ticket_id=101,
            workspace_id="ws-a",
            product="pg",
            product_version="16",
            business_version=8,
            solution_revision=8,
            embedding=[3.0, 4.0, 0.0],
        )
        assert dup8["status"] == "duplicate" and dup8["applied"] is False

        # Stale DELETE(v5) after UPSERT(v8) does not remove v8
        stale_del = await store.delete(ticket_id=101, business_version=5, solution_revision=4)
        assert stale_del["status"] == "stale" and stale_del["applied"] is False
        assert pool.connection.rows[("qwen_local:Qwen3-Embedding-0.6B", 101)]["active"] is True

        # Idempotent delete at v9
        d9 = await store.delete(ticket_id=101, business_version=9, solution_revision=8)
        assert d9["status"] == "deleted" and d9["applied"] is True
        d9_dup = await store.delete(ticket_id=101, business_version=9, solution_revision=8)
        assert d9_dup["status"] == "duplicate" and d9_dup["applied"] is False

        hnsw_creates = [
            sql for sql, _ in pool.connection.executed if _hnsw_index_name("qwen_local:Qwen3-Embedding-0.6B", 3) in sql
        ]
        assert len(hnsw_creates) == 1

    asyncio.run(_run())


def test_search_enforces_scope_model_and_exclude_ticket():
    async def _run():
        pool = _FakeExpPool()
        store = ExperienceVectorStore(pool, "qwen_local:Qwen3-Embedding-0.6B", supports_iterative_scan=False)
        with pytest.raises(ValueError):
            await store.search(
                workspace_id=" ",
                product="pg",
                product_version="16",
                query_embedding=[1.0, 0.0],
            )
        with pytest.raises(ModelMismatchError):
            await store.search(
                workspace_id="ws-a",
                product="pg",
                product_version="16",
                query_embedding=[1.0, 0.0],
                expected_model="local:local-hash-384-v1",
            )
        pool.connection.search_results = [
            {"ticket_id": 7, "solution_revision": 4, "score": 0.912},
        ]
        hits = await store.search(
            workspace_id="ws-a",
            product="pg",
            product_version="16",
            query_embedding=[1.0, 0.0],
            top_k=50,
            exclude_ticket_id=99,
            expected_model="qwen_local:Qwen3-Embedding-0.6B",
        )
        assert hits == [{"ticketId": 7, "solutionRevision": 4, "score": 0.912}]
        sql, args = pool.connection.fetched[-1]
        assert "WITH scoped AS MATERIALIZED" in sql
        assert "ticket_id <> $7" in sql
        assert 99 in args

    asyncio.run(_run())
