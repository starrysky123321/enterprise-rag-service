import asyncio
from dataclasses import replace
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError

from src.rag.models import RetrievedChunk, RetrievalFilter
from src.rag.retrieval.experience import RankRequest, score_cases
from src.rag.retrieval.parent import authorized_parents, blend, expand, passages


def test_case_rank_normalized_and_scoped():
    request = RankRequest(
        query="故障", candidates=[{"id": str(n), "text": str(n)} for n in range(3)]
    )
    provider = AsyncMock()
    provider.embed_query.return_value = [1, 0]
    provider.embed_documents.return_value = [[0, 2], [3, 0], [-1, 0]]
    assert asyncio.run(score_cases(provider, request)) == [
        {"id": "1", "score": 1},
        {"id": "0", "score": 0},
        {"id": "2", "score": -1},
    ]
    provider.embed_documents.assert_awaited_once_with(["0", "1", "2"])
    for invalid in ([[0, 0]], [[float("nan")]], [[1]], [[1, 0]]):
        provider.embed_documents.return_value = invalid
        with pytest.raises(ValueError):
            asyncio.run(score_cases(provider, request))


def test_bad_case_request():
    case = {"id": "1", "text": "symptom"}
    for invalid in (
        [case, case],
        [case] * 101,
        [{**case, "text": " "}],
        [{**case, "solution": "private"}],
    ):
        with pytest.raises(ValidationError):
            RankRequest(query="symptom", candidates=invalid)


def test_scoped_expansion_and_citations():
    hit = RetrievedChunk("a", "chunk-2", "doc", "symptoms", 0.2, product_version="16")
    other = replace(hit, doc_id="b")
    store = AsyncMock()
    store.list_chunks.return_value = [
        replace(hit, chunk_id="chunk-12", text="Solution: repaired", page_number=4),
        replace(hit, chunk_id="chunk-3", text="next"),
        replace(hit, chunk_id="chunk-1", text="title"),
        hit,
        other,
        replace(hit, chunk_id="chunk-4", text="wrong", product_version="15"),
        replace(hit, chunk_id="chunk-5", text="wrong", department="sales"),
    ]
    scope = RetrievalFilter(allowed_doc_ids=("a",), product_version="16")
    for deny in (None, RetrievalFilter(), replace(scope, deny_all=True)):
        assert not asyncio.run(authorized_parents(store, [hit], deny))
    store.list_chunks.assert_not_called()
    parents = asyncio.run(authorized_parents(store, [hit, other], scope))
    store.list_chunks.assert_awaited_once_with(doc_id="a")
    assert passages([hit], parents)[0].text == "title symptoms"
    result = expand("fix", [hit], parents)
    assert [x.text for x in result] == ["symptoms", "next", "Solution: repaired", "title"]
    assert result[2].page_number == 4 and result[2].chunk_id == "chunk-12"
    assert len("\n".join(x.text for x in expand("fix", [hit], parents, 11))) <= 11


def test_blend_uses_original_metadata_and_stable_ties():
    a, b, c = [RetrievedChunk(x, "0", "doc", "body", 0.2) for x in "abc"]
    assert blend([a, b, c], [replace(b, text="prefix", score=9), a, c]) == [a, b, c]
    assert blend([a, b, c], [c, b, a]) == [a, c, b]
    with pytest.raises(ValueError):
        blend([a, b], [a, a])


def test_case_cache_respects_candidate_removal_edits_and_eviction():
    from src.rag.retrieval.experience import CaseEncoder

    provider = AsyncMock()
    provider.embed_documents.side_effect = lambda texts: [[ord(t)] for t in texts]
    encoder = CaseEncoder(provider, capacity=2)
    assert asyncio.run(encoder.embed_documents(["a", "a", "b"])) == [[97], [97], [98]]
    assert asyncio.run(encoder.embed_documents(["b"])) == [[98]]
    assert provider.embed_documents.await_count == 1
    assert asyncio.run(encoder.embed_documents(["c", "b"])) == [[99], [98]]
    assert len(encoder.cache) == 2
    asyncio.run(encoder.embed_documents(["a"]))
    assert provider.embed_documents.await_count == 3


def test_retrieval_scopes_top20_before_reranking_and_falls_back():
    from src.rag.pipeline.services import RAGRetrievalService

    encoder, store, reranker = AsyncMock(), AsyncMock(), AsyncMock()
    encoder.embed_query.return_value = [1]
    hits = [RetrievedChunk(str(n), "chunk-0", "test", "symptom", 0.9) for n in range(24)]
    store.similarity_search.return_value = [hits[0], *hits]
    store.list_chunks.side_effect = lambda doc_id: [
        hits[int(doc_id)],
        replace(hits[int(doc_id)], chunk_id="chunk-1", text="solution: fix"),
    ]
    reranker.model_name = "test"
    reranker.rerank.side_effect = lambda **kw: list(reversed(kw["chunks"]))
    service = RAGRetrievalService(
        embedding_provider=encoder,
        vector_store=store,
        reranker=reranker,
        default_top_k=5,
        prefetch_k=40,
        document_rerank=True,
        reranker_fail_open=True,
    )
    scope = RetrievalFilter(allowed_doc_ids=tuple(str(i) for i in range(1, 24)))
    result = asyncio.run(service.retrieve(query="query", filters=scope, expand_parents=True))
    assert len(result) == 10 and result[1].doc_id == "20" and result[5].text == "solution: fix"
    assert reranker.rerank.await_args.kwargs["top_n"] == 20
    assert store.list_chunks.await_count == 20
    reranker.rerank.side_effect = TimeoutError()
    fallback = asyncio.run(service.retrieve(query="query", filters=scope))
    assert [h.doc_id for h in fallback] == ["1", "2", "3", "4", "5"]
