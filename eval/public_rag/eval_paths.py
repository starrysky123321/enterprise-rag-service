"""Local files shared by dataset preparation, retrieval and offline verification."""
import os
from pathlib import Path


def directory(key: str, default: Path) -> Path:
    return Path(os.environ.get(key) or default).expanduser().resolve()


ROOT = Path(__file__).resolve().parents[2]
DATA = directory("RAG_EVAL_DATA", ROOT / "data" / "public_rag")
REPORTS = directory("RAG_EVAL_REPORTS", ROOT / "eval" / "reports")
HUB = directory("HF_HUB_CACHE", directory("HF_HOME", Path.home() / ".cache" / "huggingface") / "hub")
BGE = HUB / "models--BAAI--bge-small-en-v1.5/snapshots/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
RERANK = HUB / "models--cross-encoder--ms-marco-MiniLM-L6-v2/snapshots/233902d25c440f23af6f7d6e94d2946bac0bee0a"
