from __future__ import annotations

import json
import re
from collections.abc import AsyncIterator
from dataclasses import dataclass, replace
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from src.agents.cache_policy import is_no_answer_fallback
from src.infrastructure.llm.local_llm import LOCAL_EXTRACTIVE_MODEL
from src.rag.evidence import (
    EvidenceText,
    SEMANTIC_WEAK,
    detect_evidence_conflicts,
    question_clauses,
    select_local_evidence,
)
from src.rag.models import RetrievedChunk, RetrievalFilter
from src.rag.pipeline import RAGRetrievalService
from src.rag.retrieval.answerability import AnswerabilityGate
from src.rag.retrieval.sections import select_sections
from src.rag.retrieval.error_codes import (
    explicit_codes, find_error_code_definition, lookup_error_code, normalize_code_spelling,
)
from src.shared.interfaces.llm import ChatMessage, GenerationConfig, LLM, MessageRole


def citation_key(document: RetrievedChunk) -> str:
    """Return the stable, document-scoped identifier used in generated answers."""
    return f"{document.doc_id}:{document.chunk_id}"


def dense_score(document: RetrievedChunk) -> float:
    """Dense similarity kept by hybrid fusion; 0.0 when the chunk came only from keyword search."""
    return float((document.raw_scores or {}).get("dense", 0.0))


def parse_citation_keys(answer: str) -> set[str]:
    """Extract bracketed citation identifiers from an answer."""
    return set(re.findall(r"\[([^\]]+)\]", answer))


class AgenticRAGState(TypedDict):
    original_query: str
    current_query: str
    messages: list[dict[str, str]]
    filters: dict[str, Any]
    retrieval_attempts: int
    retrieved_documents: list[RetrievedChunk]
    relevant_documents: list[RetrievedChunk]
    answer: str | None
    citations: list[dict[str, Any]]
    groundedness_result: dict[str, Any] | None
    failure_reason: str | None
    query_type: str
    first_round_status: str | None
    first_round_reason: str | None
    conflict_detected: bool


@dataclass(slots=True)
class AgenticRAGResult:
    status: str
    answer: str
    citations: list[dict[str, Any]]
    retrieval_attempts: int
    failure_reason: str | None
    refined_query: str
    decision: str = "ANSWER"
    conflict_detected: bool = False
    first_round_status: str | None = None
    first_round_reason: str | None = None


_RETRY_BOILERPLATE = re.compile(
    r"(?:https?://\S+|Hi there[,!]?|Hello[,!]?|Any help\??|Thanks?!|Thank's!?|Please help\.?"
    r"|请问|麻烦看一下|谢谢|感激不尽)",
    re.I,
)
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_TECH_TOKEN_RE = re.compile(
    r"\b(?:[A-Z][A-Z0-9_-]{2,}|CVE-\d{4}-\d{4,7}|[A-Z][a-z]+(?:[A-Z][a-zA-Z0-9]+)+|[a-z]+_[a-z0-9_]+|v?\d+(?:\.\d+)+)\b"
)


class LangGraphRAGService:
    """Bounded corrective RAG graph; infrastructure stays outside graph state."""

    NO_EVIDENCE = "证据不足，无法基于当前可访问资料给出可靠结论。"
    CONFLICT_NOTICE = "检索到的多条文档存在相互冲突结论，已拒绝直接自动作答并需人工裁决。"

    def __init__(
        self, *, retrieval_service: RAGRetrievalService, llm: LLM,
        max_retrieval_attempts: int = 2, relevance_threshold: float = 0.08,
        answerability_gate: AnswerabilityGate | None = None,
        section_selection_enabled: bool = False,
        decision_rewrite_v2_enabled: bool = True,
        decision_conflict_detection_enabled: bool = True,
        rrf_admission_ratio: float = 0.0,
        retry_rrf_admission_ratio: float = 0.0,
        rrf_k: int = 60,
        extractive_multi_clause_bypass: bool = True,
    ) -> None:
        if not 1 <= max_retrieval_attempts <= 3:
            raise ValueError("max_retrieval_attempts must be between 1 and 3")
        self._retrieval = retrieval_service
        self._llm = llm
        self._max_attempts = max_retrieval_attempts
        self._relevance_threshold = relevance_threshold
        self._gate = answerability_gate
        self._sections = section_selection_enabled
        self._parents = self._sections and getattr(retrieval_service, "document_rerank", False) is True
        self._rewrite_v2 = decision_rewrite_v2_enabled
        self._conflict_detection = decision_conflict_detection_enabled
        self._rrf_admission_ratio = rrf_admission_ratio
        self._retry_rrf_admission_ratio = retry_rrf_admission_ratio
        self._rrf_k = getattr(retrieval_service, "_rrf_k", rrf_k) or rrf_k
        self._extractive_multi_clause_bypass = extractive_multi_clause_bypass
        self._graph = self._build_graph()

    def _build_graph(self):
        graph = StateGraph(AgenticRAGState)
        graph.add_node("classify_query", self._classify_query)
        graph.add_node("rewrite_query", self._rewrite_query)
        graph.add_node("retrieve_documents", self._retrieve_documents)
        graph.add_node("grade_documents", self._grade_documents)
        graph.add_node("generate_answer", self._generate_answer)
        graph.add_node("verify_groundedness", self._verify_groundedness)
        graph.add_node("reject_answer", self._reject_answer)
        graph.add_edge(START, "classify_query")
        graph.add_edge("classify_query", "rewrite_query")
        graph.add_edge("rewrite_query", "retrieve_documents")
        graph.add_edge("retrieve_documents", "grade_documents")
        graph.add_conditional_edges(
            "grade_documents", self._after_grade,
            {"generate": "generate_answer", "retry": "rewrite_query", "reject": "reject_answer"},
        )
        graph.add_edge("generate_answer", "verify_groundedness")
        graph.add_conditional_edges(
            "verify_groundedness", self._after_verify,
            {"complete": END, "retry": "rewrite_query", "reject": "reject_answer"},
        )
        graph.add_edge("reject_answer", END)
        return graph.compile()

    async def _classify_query(self, state: AgenticRAGState) -> dict[str, Any]:
        query = state["original_query"].casefold()
        kind = "troubleshooting" if any(word in query for word in ("错误", "超时", "故障", "error", "timeout")) else "knowledge"
        return {"query_type": kind}

    async def _rewrite_query(self, state: AgenticRAGState) -> dict[str, Any]:
        original = state["original_query"].strip()
        attempt = state["retrieval_attempts"]
        if attempt == 0:
            rewritten = original
        elif not self._rewrite_v2:
            # Rollback legacy expansion behavior while preserving critical entities.
            entities = re.findall(r"\b(?:[A-Z][A-Z0-9_-]{2,}|v?\d+(?:\.\d+)+)\b", original)
            suffix = " 排障 原因 配置 变更 解决方案"
            rewritten = f"{original}{suffix} {' '.join(entities)}".strip()
        else:
            norm = normalize_code_spelling(original)
            lines = [ln.strip() for ln in norm.splitlines() if ln.strip()]
            raw_head = lines[0] if lines else norm[:160]
            head = re.sub(r"\s+", " ", _RETRY_BOILERPLATE.sub(" ", raw_head)).strip() or raw_head
            body = _RETRY_BOILERPLATE.sub(" ", " ".join(lines[1:]))
            body = re.sub(r"\s+", " ", body).strip()
            filters = state.get("filters") or {}
            scope_tokens = [
                str(v).strip()
                for v in (filters.get("product_name"), filters.get("product_version"))
                if isinstance(v, str) and v.strip() and v.strip().casefold() not in norm.casefold()
            ]
            entities = list(dict.fromkeys([*explicit_codes(norm), *_TECH_TOKEN_RE.findall(norm), *scope_tokens]))
            parts = [head]
            for ent in entities:
                if ent not in head:
                    parts.append(ent)
            if body:
                parts.append(" ".join(body.split()[:45]))
            candidate = " ".join(parts).strip()
            if candidate != original:
                rewritten = candidate
            elif _CJK_RE.search(original):
                rewritten = f"{original} 排障 原因 配置 解决方案 {' '.join(entities)}".strip()
            else:
                rewritten = f"{original} troubleshooting root cause solution {' '.join(entities)}".strip()
        return {"current_query": rewritten}

    async def _retrieve_documents(self, state: AgenticRAGState) -> dict[str, Any]:
        raw = state["filters"]
        filters = RetrievalFilter(
            allowed_doc_ids=tuple(raw.get("allowed_doc_ids", ())),
            product_name=raw.get("product_name"), product_version=raw.get("product_version"),
            document_types=tuple(raw.get("document_types", ())),
            knowledge_space_id=raw.get("knowledge_space_id"), department=raw.get("department"),
            deny_all=bool(raw.get("deny_all", False)),
        )
        documents = await self._retrieval.retrieve(
            query=state["current_query"], top_k=100 if self._sections else 8, filters=filters,
            **({"expand_parents": True} if self._parents else {}),
        )
        return {
            "retrieved_documents": documents,
            "retrieval_attempts": state["retrieval_attempts"] + 1,
        }

    async def _grade_documents(self, state: AgenticRAGState) -> dict[str, Any]:
        documents = state["retrieved_documents"]
        attempt = state["retrieval_attempts"]
        first_status = state.get("first_round_status")
        first_reason = state.get("first_round_reason")

        def _with_first_round(payload: dict[str, Any]) -> dict[str, Any]:
            if attempt == 1 and first_status is None:
                is_ok = bool(payload.get("relevant_documents"))
                payload["first_round_status"] = "accepted" if is_ok else "rejected"
                payload["first_round_reason"] = None if is_ok else payload.get("failure_reason")
            return payload

        if documents and self._gate and self._gate.probability(documents) < self._gate.threshold:
            return _with_first_round({"relevant_documents": [], "failure_reason": "insufficient_evidence", "conflict_detected": False})

        ratio = self._retry_rrf_admission_ratio if attempt > 1 and self._retry_rrf_admission_ratio > 0 else self._rrf_admission_ratio
        if ratio > 0.0 and documents:
            # Apply scale-invariant RRF consensus check only when hybrid routes (bm25/dense) populate raw_scores.
            has_hybrid = any(doc.raw_scores and len(doc.raw_scores) > 0 for doc in documents)
            if has_hybrid:
                max_rrf = 2.0 / (self._rrf_k + 1)
                top_rrf = max(float(doc.score) for doc in documents)
                if (top_rrf / max_rrf) < ratio:
                    return _with_first_round({"relevant_documents": [], "failure_reason": "insufficient_evidence", "conflict_detected": False})

        if self._sections and not self._parents:
            documents = select_sections(state["original_query"], documents)
        definition = find_error_code_definition(
            lookup_error_code(state["original_query"]), documents,
        )
        stop_words = {
            "the", "a", "an", "is", "are", "what", "which", "how", "after", "for",
            "of", "to", "and", "or", "in", "on", "请", "什么", "如何", "的", "和",
        }
        tokens = {
            token for token in re.findall(r"\w+(?:[.-]\w+)*", state["original_query"].casefold())
            if token not in stop_words and len(token) > 1
        }
        relevant: list[RetrievedChunk] = []
        for document in documents:
            document_tokens = set(re.findall(r"\w+(?:[.-]\w+)*", document.text.casefold()))
            overlap = len(tokens & document_tokens) / max(1, len(tokens))
            semantically_close = dense_score(document) >= SEMANTIC_WEAK
            if (
                document is definition or overlap >= self._relevance_threshold
                or document.score > 0.75 or semantically_close
            ):
                relevant.append(document)
        codes = explicit_codes(state["original_query"])
        if codes:
            scoped = [document for document in relevant if codes & explicit_codes(document.text)]
            if scoped:
                relevant = scoped
        if self._parents and relevant:
            allowed = {doc.doc_id for doc in relevant}
            relevant = [doc for doc in documents if doc.doc_id in allowed and
                        (doc in relevant or doc.retrieval_sources == ("parent",))]
        conflict_detected = False
        failure_reason = None if relevant else "no_relevant_documents"
        if relevant and self._conflict_detection:
            conflict_found, _ = detect_evidence_conflicts(
                state["original_query"],
                [EvidenceText(doc.text, doc.product_version, dense_score(doc)) for doc in relevant],
            )
            if conflict_found:
                conflict_detected = True
                relevant = []
                failure_reason = "conflicting_evidence"
        if relevant and self._llm.model_name == LOCAL_EXTRACTIVE_MODEL:
            relevant = self._extractive_context(state["original_query"], relevant)
            if not relevant:
                failure_reason = "insufficient_evidence"
        return _with_first_round({
            "relevant_documents": relevant,
            "failure_reason": failure_reason,
            "conflict_detected": conflict_detected,
        })

    def _after_grade(self, state: AgenticRAGState) -> str:
        if state["relevant_documents"]:
            return "generate"
        return "retry" if state["retrieval_attempts"] < self._max_attempts else "reject"

    async def _generate_answer(self, state: AgenticRAGState) -> dict[str, Any]:
        documents = state["relevant_documents"]
        if self._llm.model_name == LOCAL_EXTRACTIVE_MODEL:
            return self._extractive_answer(documents)

        question = state["original_query"]
        if self._extractive_multi_clause_bypass and len(question_clauses(question)) > 1:
            direct = self._extractive_context(question, documents)
            if len({document.doc_id for document in direct}) > 1:
                return self._extractive_answer(direct)

        # Keep generation labels short while retaining stable, scoped citations in the API.
        sources = {str(position): document for position, document in enumerate(documents, 1)}
        evidence = "\n".join(
            f"[{label}] {doc.source} page={doc.page_number}: {doc.text}"
            for label, doc in sources.items()
        )
        messages = [
            ChatMessage(role=MessageRole.SYSTEM, content=(
                "你是企业技术支持助手。用提问的语言简洁作答，只回答用户明确问到的内容。"
                '返回 JSON 对象 {"answer":"直接结论","citations":[1,2]}，citations 是支持结论的证据编号。'
                "不得添加证据中没有明确出现的环境、机制、原因、参数或操作；"
                "回答前逐项核对问题要求的事实。相关排查建议无法证明具体的版本、配置或数值。"
                f"任何必需事实缺少直接证据时，answer 填「{self.NO_EVIDENCE}」，citations 留空。"
            )),
            ChatMessage(role=MessageRole.USER, content=f"问题：{question}\n证据：\n{evidence}"),
        ]
        try:
            response = await self._llm.generate(
                messages, config=GenerationConfig(
                    temperature=0.0, max_tokens=320, timeout_s=20,
                    response_format={"type": "json_object"},
                ),
            )
            answer = response.content.strip()
        except Exception:
            answer = ""
        if answer.strip("「」") == self.NO_EVIDENCE or is_no_answer_fallback(answer, exact=True):
            return {"answer": None, "citations": [], "failure_reason": "insufficient_evidence"}
        if not answer:
            extractive = self._extractive_context(question, documents)
            if not extractive:
                return {"answer": None, "citations": [], "failure_reason": "insufficient_evidence"}
            return self._extractive_answer(extractive)
        if answer.startswith("{"):
            try:
                payload = json.loads(answer)
            except json.JSONDecodeError:
                payload = {}
            text, labels = payload.get("answer"), payload.get("citations")
            if not isinstance(text, str) or not text.strip() or not isinstance(labels, list):
                return {"answer": None, "citations": [], "failure_reason": "ungrounded_answer"}
            if not all(type(label) is int for label in labels):
                return {"answer": None, "citations": [], "failure_reason": "ungrounded_answer"}
            if text.strip().strip("「」") == self.NO_EVIDENCE or is_no_answer_fallback(text, exact=True):
                return {"answer": None, "citations": [], "failure_reason": "insufficient_evidence"}
            answer = " ".join([text.strip(), *(f"[{label}]" for label in labels)]).strip()
        answer = re.sub(
            r"\[(\d+)\]",
            lambda match: f"[{citation_key(sources[match[1]])}]" if match[1] in sources else match[0],
            answer,
        )
        return {"answer": answer, "citations": self._citations(answer, documents)}

    @staticmethod
    def _extractive_context(question: str, documents: list[RetrievedChunk]) -> list[RetrievedChunk]:
        selected = select_local_evidence(
            question,
            [EvidenceText(doc.text, doc.product_version, dense_score(doc)) for doc in documents],
            limit=4,
        )
        return [replace(documents[index], text=text) for index, text in selected]

    def _extractive_answer(self, documents: list[RetrievedChunk]) -> dict[str, Any]:
        evidence_lines = "\n".join(
            f"- {doc.text.strip()[:420].replace('[', '(').replace(']', ')')} [{citation_key(doc)}]"
            for doc in documents
        )
        answer = f"检索到的证据（本地抽取）\n{evidence_lines}"
        return {"answer": answer, "citations": self._citations(answer, documents)}

    @staticmethod
    def _citations(answer: str, documents: list[RetrievedChunk]) -> list[dict[str, Any]]:
        keys = parse_citation_keys(answer)
        return [
            {
                "source": doc.source, "doc_id": doc.doc_id, "chunk_id": doc.chunk_id,
                "citation_key": citation_key(doc),
                "snippet": doc.text[:280], "page_number": doc.page_number,
            }
            for doc in documents
            if citation_key(doc) in keys
        ]

    async def _verify_groundedness(self, state: AgenticRAGState) -> dict[str, Any]:
        valid = {citation_key(doc) for doc in state["relevant_documents"]}
        cited = parse_citation_keys(state["answer"] or "")
        grounded = bool(cited) and cited.issubset(valid)
        return {
            "groundedness_result": {
                "grounded": grounded,
                "cited": sorted(cited),
                "check": "citation_id_integrity_only",
            },
            "failure_reason": None if grounded else state["failure_reason"] or "ungrounded_answer",
            **({"answer": state["answer"], "citations": state["citations"]} if grounded else {}),
        }

    def _after_verify(self, state: AgenticRAGState) -> str:
        if state["groundedness_result"] and state["groundedness_result"].get("grounded"):
            return "complete"
        return "retry" if state["retrieval_attempts"] < self._max_attempts else "reject"

    async def _reject_answer(self, state: AgenticRAGState) -> dict[str, Any]:
        msg = self.CONFLICT_NOTICE if state.get("conflict_detected") else self.NO_EVIDENCE
        return {"answer": msg, "citations": []}

    @staticmethod
    def initial_state(*, question: str, filters: dict[str, Any]) -> AgenticRAGState:
        question = normalize_code_spelling(question)
        return {
            "original_query": question, "current_query": question, "messages": [],
            "filters": filters, "retrieval_attempts": 0, "retrieved_documents": [],
            "relevant_documents": [], "answer": None, "citations": [],
            "groundedness_result": None, "failure_reason": None, "query_type": "unknown",
            "first_round_status": None, "first_round_reason": None, "conflict_detected": False,
        }

    async def run(self, *, question: str, filters: dict[str, Any]) -> AgenticRAGResult:
        final = await self._graph.ainvoke(self.initial_state(question=question, filters=filters))
        rejected = bool(final.get("failure_reason")) and not final.get("citations")
        conflict = bool(final.get("conflict_detected")) or final.get("failure_reason") == "conflicting_evidence"
        decision = ("CONFLICT" if conflict else "NO_EVIDENCE") if rejected else "ANSWER"
        default_msg = self.CONFLICT_NOTICE if conflict else self.NO_EVIDENCE
        return AgenticRAGResult(
            status="rejected" if rejected else "ok",
            answer=final["answer"] or default_msg,
            citations=final["citations"],
            retrieval_attempts=final["retrieval_attempts"],
            failure_reason=final.get("failure_reason"),
            refined_query=final["current_query"],
            decision=decision,
            conflict_detected=conflict,
            first_round_status=final.get("first_round_status"),
            first_round_reason=final.get("first_round_reason"),
        )

    async def stream(self, *, question: str, filters: dict[str, Any]) -> AsyncIterator[tuple[str, dict[str, Any]]]:
        event_names = {
            "classify_query": "query_classified", "rewrite_query": "query_rewritten",
            "retrieve_documents": "documents_retrieved", "generate_answer": "answer_generating",
            "reject_answer": "answer_rejected",
        }
        yield "retrieval_started", {"attempt": 1}
        async for update in self._graph.astream(
            self.initial_state(question=question, filters=filters), stream_mode="updates"
        ):
            for node, values in update.items():
                event = event_names.get(node)
                if node == "verify_groundedness":
                    verification = values.get("groundedness_result") or {}
                    event = (
                        "answer_completed"
                        if verification.get("grounded")
                        else "answer_verification_failed"
                    )
                if event:
                    safe = {key: value for key, value in values.items() if key not in {"retrieved_documents", "relevant_documents"}}
                    if node == "generate_answer":
                        safe.pop("answer", None)
                        safe.pop("citations", None)
                    if node == "retrieve_documents":
                        safe["count"] = len(values.get("retrieved_documents", []))
                    yield event, safe
