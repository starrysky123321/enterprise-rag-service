# PublicRAG Evaluation Adapters (`TechQA-RAG-Eval` & `MetaRAG_Cross-Issue_OSSQA`)

Adapters, integrity verifiers, resumable offline BGE embedding cache builders, 4-arm retrieval/reranking benchmarks, and unit tests for evaluating `enterprise-rag-service` retrieval & extractive refusal components on two public datasets without modifying production code or raw data.

## Files
- `fetch_and_verify.py`: Anonymous HTTPS read-only downloader, safe zip extractor (rejects `..`, absolute paths, symlinks, zip bombs), SHA256 & `MANIFEST.sha256` verifier (`inventory.json`). MetaRAG `test` split is intentionally sealed and never downloaded.
- `audit_datasets.py`: Deep dataset audit (`dataset_audit.json`) and deterministic document-grouped TechQA split (`techqa_frozen_split.json`, `seed=20261215`, NOT an official test split).
- `common.py`: SQLite FTS5 BM25 index, resumable numpy float32 BGE embedding cache, RRF fusion, verified local MiniLM Cross-Encoder reranker IPC, metrics (`Recall@5/10`, `MRR@10`, `P50/P95`, lexical overlap buckets, transitions), and `select_local_evidence` extractive refusal scorer.
- `precache_techqa_bge.py`: 4-process parallel offline BGE-small-en-v1.5 embedding pre-cacher for all 28,481 TechQA documents.
- `run_metarag_eval.py`: MetaRAG 100-dev 4-arm benchmark (`bm25_only`, `bge_only`, `hybrid_rrf`, `hybrid_rerank`), strictly excluding `known_context_document_ids`.
- `run_techqa_eval.py`: TechQA 910-query (610 answerable + 300 unanswerable) 4-arm benchmark on full 28,481-doc corpus + separate extractive refusal evaluation.
- `test_public_rag.py`: Unit tests for zip safety, anti-leakage, document-grouped split, and retrieval metrics.

## Replay Commands
The TechQA A/B/C results have a separate [offline verification script](../techqa/README.md). The older benchmarks below require local datasets and model caches. Adjust the absolute data and model paths in each driver before running them.
```bash
# Run from the repository root with the evaluation dependencies installed

# 1. Unit tests
python -m pytest -q eval/public_rag/test_public_rag.py

# 2. MetaRAG dev (100 queries, 9,536 docs, test sealed)
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  python eval/public_rag/run_metarag_eval.py

# 3. TechQA full (910 queries, 28,481 docs; reuses cached BGE embeddings if present)
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  python eval/public_rag/run_techqa_eval.py
```
