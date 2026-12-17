#!/usr/bin/env python3
"""Isolated offline inference worker for verified local BGE and Cross-Encoder safetensors.

Runs in an isolated Python process (e.g., /usr/bin/python3 with torch+transformers)
so the enterprise-rag-service venv does not need cross-project ML dependency installs.
Loads ONLY verified local safetensors with local_files_only=True and trust_remote_code=False.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
# Avoid NumPy 2.x vs system SciPy 1.8 ABI mismatch; BERT/MiniLM inference does not use scipy.
sys.modules["scipy"] = None

import torch
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

BGE_SNAPSHOT = Path(
    "/root/.cache/huggingface/hub/models--BAAI--bge-small-en-v1.5/"
    "snapshots/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
)
BGE_EXPECTED_SHA256 = "3c9f31665447c8911517620762200d2245a2518d6e7208acc78cd9db317e21ad"

RERANK_SNAPSHOT = Path(
    "/root/.cache/huggingface/hub/models--cross-encoder--ms-marco-MiniLM-L6-v2/"
    "snapshots/233902d25c440f23af6f7d6e94d2946bac0bee0a"
)
RERANK_EXPECTED_SHA256 = "821d1aa69520101d6e0737f78a042ae25b19e5cb9160701909d10434f4aeb0ae"


def verify_safetensors(snapshot: Path, expected_sha256: str) -> dict:
    sf = snapshot / "model.safetensors"
    if not sf.exists():
        raise FileNotFoundError(f"Missing model.safetensors in {snapshot}")
    st = sf.stat()
    h = hashlib.sha256()
    with sf.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    actual = h.hexdigest()
    if actual != expected_sha256:
        raise ValueError(f"SHA256 mismatch for {sf}: actual={actual} expected={expected_sha256}")
    return {
        "snapshot": str(snapshot),
        "size_bytes": st.st_size,
        "allocated_bytes": st.st_blocks * 512,
        "sha256": actual,
        "verified": True,
    }


def main() -> None:
    bge_info = verify_safetensors(BGE_SNAPSHOT, BGE_EXPECTED_SHA256)
    rr_info = verify_safetensors(RERANK_SNAPSHOT, RERANK_EXPECTED_SHA256)

    bge_tok = AutoTokenizer.from_pretrained(str(BGE_SNAPSHOT), local_files_only=True)
    bge_model = AutoModel.from_pretrained(
        str(BGE_SNAPSHOT), local_files_only=True, trust_remote_code=False
    ).eval()

    rr_tok = AutoTokenizer.from_pretrained(str(RERANK_SNAPSHOT), local_files_only=True)
    rr_model = AutoModelForSequenceClassification.from_pretrained(
        str(RERANK_SNAPSHOT), local_files_only=True, trust_remote_code=False
    ).eval()

    sys.stdout.write(
        json.dumps({"ready": True, "models": {"bge": bge_info, "reranker": rr_info}}) + "\n"
    )
    sys.stdout.flush()

    def embed_batch(texts: list[str], batch_size: int = 64) -> list[list[float]]:
        vectors: list[list[float]] = []
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                batch = texts[i : i + batch_size]
                encoded = bge_tok(
                    batch, padding=True, truncation=True, max_length=512, return_tensors="pt"
                )
                out = bge_model(**encoded).last_hidden_state[:, 0]
                normed = torch.nn.functional.normalize(out, p=2, dim=-1)
                vectors.extend(normed.tolist())
        return vectors

    def rerank_pairs(query: str, texts: list[str], batch_size: int = 32) -> list[float]:
        scores: list[float] = []
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                batch = texts[i : i + batch_size]
                encoded = rr_tok(
                    [query] * len(batch),
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                )
                logits = rr_model(**encoded).logits.squeeze(-1)
                if logits.ndim == 0:
                    scores.append(float(logits.item()))
                else:
                    scores.extend(float(x) for x in logits.tolist())
        return scores

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        op = req.get("op")
        if op == "embed_docs":
            resp = {"vectors": embed_batch(req["texts"])}
        elif op == "embed_query":
            resp = {"vector": embed_batch([req["text"]], batch_size=1)[0]}
        elif op == "rerank":
            resp = {"scores": rerank_pairs(req["query"], req["texts"])}
        elif op == "quit":
            break
        else:
            resp = {"error": f"Unknown op: {op}"}
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
