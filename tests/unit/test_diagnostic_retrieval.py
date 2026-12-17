import asyncio
import json

import pytest

from src.agents.langgraph_rag import LangGraphRAGService
from src.infrastructure.llm.local_llm import LocalExtractiveLLM
from src.rag.models import RetrievedChunk
from src.rag.retrieval.answerability import FEATURES, AnswerabilityGate, features
from src.rag.retrieval.rrf import reciprocal_rank_fusion
from src.rag.retrieval.sections import select_sections
from src.rag.ingestion.chunking.token_window import TokenWindowChunkingStrategy


def hit(doc, n=0, text="test"):
    return RetrievedChunk(doc, str(n), "test", text, 0.8)


def test_weighted_routes_and_raw_scores():
    for source in ("bm25", "postgres_fts"):
        routes = {"dense": [hit("z")], source: [hit("a")]}
        results = reciprocal_rank_fusion(routes, keyword_weight=0.4, rrf_k=10)
        assert results[0].doc_id == "z"
        assert results[0].raw_scores == {"dense": 0.8}
        assert results[1].score == pytest.approx(0.8 / 11)
        assert reciprocal_rank_fusion(routes, keyword_weight=0.7)[0].doc_id == "a"
        with pytest.raises(ValueError):
            reciprocal_rank_fusion(routes, keyword_weight=float("nan"))


def test_score_features_are_route_aware():
    doc = hit("z")
    assert features([doc]) == ()
    doc.raw_scores = {"dense": 0.5, "postgres_fts": 1.1}
    assert features([doc]) == (0.5, 0, 0, 1, 1, 1)
    doc.raw_scores = {"dense": float("nan")}
    assert features([doc]) == ()


def test_sections_stay_within_candidates_and_budget():
    docs = [
        hit("z", 0, "failure"),
        hit("z", 1, "原因：容量不足"),
        hit("z", 2, "解决方案：增加容量"),
    ]
    assert [d.chunk_id for d in select_sections("为什么", docs)] == ["0", "1"]
    assert [d.chunk_id for d in select_sections("how", docs)] == ["0", "2"]
    selected = select_sections("why", docs, budget=10)
    assert len("\n".join(d.text for d in selected)) <= 10
    assert docs[1].text == "原因：容量不足"


def test_offline_tokenizer_preserves_tail_and_chinese(tmp_path):
    tokenizers = pytest.importorskip("tokenizers")
    tok = tokenizers.Tokenizer(tokenizers.models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    tok.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    path = str(tmp_path / "tokenizer.json")
    tok.save(path)
    strategy = TokenWindowChunkingStrategy(path)
    kw = dict(text="中文 test log 故障 end", doc_id="d", source="s", chunk_size=3)
    chunks = strategy.chunk(**kw, chunk_overlap=1)
    assert [c.text for c in chunks] == ["中文 test log", "log 故障 end"]
    with pytest.raises(ValueError):
        strategy.chunk(**kw, chunk_overlap=3)


def test_gate_rejects_before_generation_after_retry(tmp_path):
    class Retrieval:
        async def retrieve(self, **kwargs):
            doc = hit("d", text="service error response")
            doc.raw_scores = {"dense": 0.8}
            return [doc]

    path = tmp_path / "gate.json"
    config = dict(features=FEATURES, weights=[0] * 6, intercept=-10, threshold=0.5)
    path.write_text(json.dumps(config))
    service = LangGraphRAGService(
        retrieval_service=Retrieval(),
        llm=LocalExtractiveLLM(),
        answerability_gate=AnswerabilityGate.load(str(path)),
    )
    r = asyncio.run(service.run(question="service error response", filters={}))
    assert (r.status, r.retrieval_attempts, r.citations) == ("rejected", 2, [])
    config["features"] = []
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError):
        AnswerabilityGate.load(str(path))
