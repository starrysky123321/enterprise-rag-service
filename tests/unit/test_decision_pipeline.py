import asyncio

from src.agents.langgraph_rag import LangGraphRAGService
from src.infrastructure.llm.local_llm import LocalExtractiveLLM
from src.rag.evidence import EvidenceText, detect_evidence_conflicts, select_local_evidence
from src.rag.models import RetrievedChunk
from src.shared.interfaces.llm import LLMResponse


def test_select_local_evidence_supports_cve_and_multiline_queries():
    question = (
        "Help with Security Bulletin: Vulnerability in WebSphere (CVE-2015-4911)\n\n"
        "Hi there\n"
        "We saw this issue in production.\n"
        "What does CVE-2015-4911 affect?\n"
        "What is the remediation?"
    )
    candidates = [
        EvidenceText("Security Bulletin CVE-2015-4911 affects WebSphere Application Server.", semantic_score=0.8),
        EvidenceText("Upgrade WebSphere to fix pack 8.5.5.8 for remediation.", semantic_score=0.7),
        EvidenceText("Applies to production deployments using default TLS ciphers.", semantic_score=0.65),
        EvidenceText("Extra unrelated note in candidate 3.", semantic_score=0.61),
        EvidenceText("Another unrelated note in candidate 4.", semantic_score=0.60),
    ]
    selected = select_local_evidence(question, candidates, limit=3)
    assert selected
    assert len(selected) <= 3
    assert any("CVE-2015-4911" in text for _, text in selected)
    # Must still reject partial code prefixes like CFG-5120 vs CFG-51200
    assert select_local_evidence("What does CFG-5120 mean?", [EvidenceText("CFG-51200 means expiring")], limit=2) == []


def test_detect_evidence_conflicts_same_version_vs_distinct_versions():
    same_scope_conflict = [
        EvidenceText("In version 3.2, the default connection timeout is 30 seconds.", "3.2"),
        EvidenceText("In version 3.2, the default connection timeout is 60 seconds.", "3.2"),
    ]
    has_conflict, reason = detect_evidence_conflicts(
        "What is the default connection timeout in 3.2?", same_scope_conflict,
    )
    assert has_conflict is True
    assert reason and "conflicting_evidence" in reason

    diff_version_docs = [
        EvidenceText("In version 3.1, the default connection timeout is 60 seconds.", "3.1"),
        EvidenceText("In version 3.2, the default connection timeout is 30 seconds.", "3.2"),
    ]
    has_conflict_diff, _ = detect_evidence_conflicts(
        "What is the default connection timeout in 3.2?", diff_version_docs,
    )
    assert has_conflict_diff is False


def test_langgraph_conflict_abstains_cleanly_and_supports_rollback():
    class ConflictingRetrieval:
        def __init__(self):
            self.calls = 0

        async def retrieve(self, **kwargs):
            self.calls += 1
            return [
                RetrievedChunk(
                    doc_id="doc-a", chunk_id="c1", source="guide-a.md",
                    text="In version 3.2, the default idle timeout is 30 seconds.",
                    score=0.92, product_version="3.2",
                ),
                RetrievedChunk(
                    doc_id="doc-b", chunk_id="c1", source="guide-b.md",
                    text="In version 3.2, the default idle timeout is 90 seconds.",
                    score=0.91, product_version="3.2",
                ),
            ]

    svc = LangGraphRAGService(
        retrieval_service=ConflictingRetrieval(),
        llm=LocalExtractiveLLM(),
        max_retrieval_attempts=2,
        decision_conflict_detection_enabled=True,
    )
    res = asyncio.run(svc.run(
        question="What is the default idle timeout in 3.2?",
        filters={"allowed_doc_ids": ["doc-a", "doc-b"], "product_version": "3.2"},
    ))
    assert res.status == "rejected"
    assert res.decision == "CONFLICT"
    assert res.conflict_detected is True
    assert res.failure_reason == "conflicting_evidence"
    assert res.retrieval_attempts == 2
    assert res.citations == []

    # Rollback toggle restores non-conflict behavior if disabled
    svc_rollback = LangGraphRAGService(
        retrieval_service=ConflictingRetrieval(),
        llm=LocalExtractiveLLM(),
        max_retrieval_attempts=1,
        decision_conflict_detection_enabled=False,
    )
    res_off = asyncio.run(svc_rollback.run(
        question="What is the default idle timeout in 3.2?",
        filters={"allowed_doc_ids": ["doc-a", "doc-b"], "product_version": "3.2"},
    ))
    assert res_off.status == "ok"


def test_langgraph_rewrite_v2_preserves_codes_and_denoise_english():
    class CapturingRetrieval:
        def __init__(self):
            self.queries = []

        async def retrieve(self, **kwargs):
            self.queries.append(kwargs["query"])
            if len(self.queries) == 1:
                return []
            return [RetrievedChunk(
                doc_id="doc-1", chunk_id="c1", source="kb.md",
                text="E_CONN_TIMEOUT on Gateway 3.2 requires increasing idleTimeout.",
                score=0.9, product_name="Gateway", product_version="3.2",
            )]

    ret = CapturingRetrieval()
    svc = LangGraphRAGService(
        retrieval_service=ret, llm=LocalExtractiveLLM(),
        max_retrieval_attempts=2, decision_rewrite_v2_enabled=True,
    )
    res = asyncio.run(svc.run(
        question="Hi there, https://example.com/logs E_CONN_TIMEOUT occurs when calling backend. Thanks!",
        filters={"allowed_doc_ids": ["doc-1"], "product_name": "Gateway", "product_version": "3.2"},
    ))
    assert res.status == "ok"
    assert res.retrieval_attempts == 2
    assert res.first_round_status == "rejected"
    assert "E_CONN_TIMEOUT" in ret.queries[1]
    assert "https://example.com" not in ret.queries[1]
    assert "排障" not in ret.queries[1]
    assert "Gateway" in ret.queries[1]
    assert "3.2" in ret.queries[1]


def test_rrf_admission_ratio_blocks_weak_first_round_and_accepts_strong_retry():
    class WeakThenStrongRetrieval:
        _rrf_k = 10

        def __init__(self):
            self.calls = 0

        async def retrieve(self, **kwargs):
            self.calls += 1
            if self.calls == 1:
                return [RetrievedChunk(
                    doc_id="d1", chunk_id="c1", source="kb.md",
                    text="Generic note about Gateway.",
                    score=0.10, raw_scores={"dense": 0.4},
                )]
            return [RetrievedChunk(
                doc_id="d2", chunk_id="c1", source="kb.md",
                text="E_TOKEN_SKEW on Aurora 2.4 requires NTP sync.",
                score=0.17, raw_scores={"dense": 0.85, "bm25": 40.0},
            )]

    svc = LangGraphRAGService(
        retrieval_service=WeakThenStrongRetrieval(),
        llm=LocalExtractiveLLM(),
        max_retrieval_attempts=2,
        rrf_admission_ratio=0.80,  # threshold = 0.80 * (2/11) = 0.1454
        retry_rrf_admission_ratio=0.80,
    )
    res = asyncio.run(svc.run(
        question="How to fix E_TOKEN_SKEW on Aurora 2.4?",
        filters={"allowed_doc_ids": ["d1", "d2"]},
    ))
    assert res.status == "ok"
    assert res.first_round_status == "rejected"
    assert res.first_round_reason == "insufficient_evidence"
    assert res.retrieval_attempts == 2
    assert res.decision == "ANSWER"



def test_extractive_answer_sanitizes_raw_brackets_without_corrupting_citations():
    class BracketedRetrieval:
        async def retrieve(self, **kwargs):
            return [
                RetrievedChunk(
                    doc_id="tech1", chunk_id="c0", source="tech1.txt",
                    text=("Prefix text [/support/docview.wss?uid=1] and [ERROR] " + ("x" * 370) + "[/truncated"),
                    score=0.9,
                )
            ]

    svc = LangGraphRAGService(
        retrieval_service=BracketedRetrieval(),
        llm=LocalExtractiveLLM(),
        max_retrieval_attempts=1,
        decision_conflict_detection_enabled=False,
    )
    res = asyncio.run(svc.run(question="What does prefix text say?", filters={"allowed_doc_ids": ["tech1"]}))
    assert res.status == "ok"
    assert [c["citation_key"] for c in res.citations] == ["tech1:c0"]
