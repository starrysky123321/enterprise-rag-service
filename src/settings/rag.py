import re
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings


class RAGSettings(BaseSettings):
    default_chunking_strategy: str = Field(default="fixed_window")
    rag_collection_name: str | None = Field(default=None)
    rag_top_k: int = Field(default=12, ge=1, le=100)
    rag_prefetch_k: int = Field(default=80, ge=1, le=200)
    rag_chunk_size: int = Field(default=800, ge=100, le=4000)
    rag_chunk_overlap: int = Field(default=120, ge=0, le=1000)
    rag_pdf_max_pages: int = Field(default=300, ge=1, le=5000)
    rag_pdf_max_mb: int = Field(default=25, ge=1, le=500)
    rag_pdf_dedupe_threshold: int = Field(default=96, ge=0, le=100)
    reranker_enabled: bool = Field(default=False)
    reranker_provider: Literal["cohere", "local", "bge_local"] = Field(default="cohere")
    reranker_model: str = Field(default="rerank-v4.0-fast")
    reranker_api_key: str | None = Field(default=None)
    embedding_provider: Literal["local", "openai", "huggingface", "qwen_local"] = Field(default="local")
    embedding_model: str = Field(default="local-hash-384-v1")
    embedding_base_url: str | None = Field(default=None)
    chroma_persist_dir: str = Field(
        default_factory=lambda: str(Path(__file__).resolve().parents[2] / "data" / "chroma")
    )
    semantic_cache_enabled: bool = Field(default=True)
    semantic_cache_similarity_threshold: float = Field(default=0.80, ge=0.0, le=1.0)
    query_refinement_enabled: bool = Field(default=True)
    query_refinement_max_tokens: int = Field(default=64, ge=1, le=512)
    query_refinement_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    bm25_enabled: bool = Field(default=True)
    dense_enabled: bool = Field(default=True)
    bm25_fetch_k: int = Field(default=40, ge=1, le=500)
    dense_fetch_k: int = Field(default=40, ge=1, le=500)
    hybrid_candidate_k: int = Field(default=40, ge=1, le=500)
    answerability_gate_file: str | None = None
    section_selection_enabled: bool = False
    rag_tokenizer_file: str | None = None
    rrf_keyword_weight: float = Field(default=0.5, gt=0, lt=1)
    rrf_k: int = Field(default=60, ge=1, le=1000)
    reranker_fail_open: bool = Field(default=True)
    reranker_timeout_s: float = Field(default=20.0, gt=0.0, le=120.0)
    decision_rewrite_v2_enabled: bool = Field(default=True)
    decision_conflict_detection_enabled: bool = Field(default=True)
    decision_rrf_admission_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    decision_retry_rrf_admission_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    bm25_database_path: str = Field(
        default_factory=lambda: str(Path(__file__).resolve().parents[2] / "data" / "bm25.db")
    )

    def resolved_rag_collection_name(self) -> str:
        if self.rag_collection_name is not None:
            return self.rag_collection_name
        if not self.embedding_model:
            raise RuntimeError("Missing EMBEDDING_MODEL in environment.")

        # Separate persisted collections by embedding config to avoid cross-model
        # dimension collisions when deployments switch providers or models.
        model_slug = re.sub(r"_+", "_", re.sub(r"[^a-z0-9]+", "_", self.embedding_model.lower()))
        model_slug = model_slug.strip("_")
        if not model_slug:
            raise RuntimeError("Could not derive RAG collection name from EMBEDDING_MODEL.")

        return f"enterprise_support_docs__{self.embedding_provider}__{model_slug}"
