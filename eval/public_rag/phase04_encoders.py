#!/usr/bin/env python3
"""GPU FP16 local safetensors encoders for Phase 04 (BGE-small, BGE-base, BGE-M3 dense, Qwen3-Embedding-0.6B).

Strict security & reproducibility rules:
  - local_files_only=True, trust_remote_code=False, safetensors only (no pickle).
  - Verifies model.safetensors SHA256 before loading.
  - Explicit torch.cuda.synchronize() for accurate throughput and query encoding latency.
  - Explicit OOM backoff (halves batch size on torch.cuda.OutOfMemoryError).
  - Counts exact token truncations (without special tokens exceeding max_tokens - num_special_tokens).
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
sys.modules["scipy"] = None

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer


@dataclass(frozen=True, slots=True)
class ModelSpec:
    key: str
    hf_repo: str
    revision: str
    local_dir: str
    pooling: str  # "cls" or "last_token"
    query_prefix: str
    max_length: int
    default_batch_size: int
    dtype: str = "float16"
    expected_safetensors_sha256: str | None = None

    def to_inference_config(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "hf_repo": self.hf_repo,
            "revision": self.revision,
            "pooling": self.pooling,
            "query_prefix": self.query_prefix,
            "max_length": self.max_length,
            "dtype": self.dtype,
            "normalize_l2": True,
        }


BGE_SMALL_SPEC = ModelSpec(
    key="bge_small",
    hf_repo="BAAI/bge-small-en-v1.5",
    revision="5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
    local_dir=(
        "/root/.cache/huggingface/hub/models--BAAI--bge-small-en-v1.5/"
        "snapshots/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
    ),
    pooling="cls",
    # Preserves existing Antigravity-Evidence/Selection baseline (no instruction prefix)
    query_prefix="",
    max_length=512,
    default_batch_size=128,
    dtype="float16",
    expected_safetensors_sha256="3c9f31665447c8911517620762200d2245a2518d6e7208acc78cd9db317e21ad",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def last_token_pool(last_hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    left_padding = bool((attention_mask[:, -1].sum() == attention_mask.shape[0]).item())
    if left_padding:
        return last_hidden_states[:, -1]
    seq_lens = attention_mask.sum(dim=1) - 1
    batch_size = last_hidden_states.shape[0]
    return last_hidden_states[torch.arange(batch_size, device=last_hidden_states.device), seq_lens]


class SafeGPUEncoder:
    """Single-model serial GPU FP16 encoder with OOM backoff and truncation tracking."""

    def __init__(self, spec: ModelSpec, device: str = "cuda") -> None:
        self.spec = spec
        self.device = device
        mdir = Path(spec.local_dir)
        sf_path = mdir / "model.safetensors"
        if not sf_path.exists():
            raise FileNotFoundError(f"Missing safetensors weights: {sf_path}")
        self.safetensors_sha256 = sha256_file(sf_path)
        if spec.expected_safetensors_sha256 and self.safetensors_sha256 != spec.expected_safetensors_sha256:
            raise ValueError(
                f"SHA256 mismatch for {sf_path}: {self.safetensors_sha256} != {spec.expected_safetensors_sha256}"
            )

        self.tokenizer = AutoTokenizer.from_pretrained(str(mdir), local_files_only=True)
        if spec.pooling == "last_token" and getattr(self.tokenizer, "padding_side", None) != "left":
            self.tokenizer.padding_side = "left"

        torch_dtype = torch.float16 if spec.dtype == "float16" else torch.float32
        self.model = AutoModel.from_pretrained(
            str(mdir),
            local_files_only=True,
            trust_remote_code=False,
            dtype=torch_dtype,
        ).to(device).eval()

        self.num_special_tokens = self.tokenizer.num_special_tokens_to_add(pair=False)
        self.effective_content_limit = max(1, spec.max_length - self.num_special_tokens)
        self.dim = int(self.model.config.hidden_size)
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()

    def _pool(self, last_hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        if self.spec.pooling == "cls":
            emb = last_hidden[:, 0]
        elif self.spec.pooling == "last_token":
            emb = last_token_pool(last_hidden, attention_mask)
        else:
            raise ValueError(f"Unsupported pooling: {self.spec.pooling}")
        return torch.nn.functional.normalize(emb.float(), p=2, dim=-1)

    def _encode_subbatch(self, texts: list[str]) -> tuple[np.ndarray, int]:
        # Count raw token lengths to record real truncation rate
        raw_enc = self.tokenizer(texts, add_special_tokens=False, truncation=False)
        trunc_count = sum(1 for ids in raw_enc["input_ids"] if len(ids) > self.effective_content_limit)

        enc = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.spec.max_length,
            return_tensors="pt",
        )
        if self.device == "cuda":
            enc = {k: v.to(self.device, non_blocking=True) for k, v in enc.items()}
        with torch.no_grad():
            out = self.model(**enc)
            vecs = self._pool(out.last_hidden_state, enc["attention_mask"])
        return vecs.detach().cpu().numpy().astype(np.float32), trunc_count

    def encode_texts(self, texts: list[str], batch_size: int | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        bs = batch_size or self.spec.default_batch_size
        out_chunks: list[np.ndarray] = []
        trunc_total = 0
        i = 0
        n = len(texts)
        while i < n:
            cur_bs = min(bs, n - i)
            try:
                vecs, t_cnt = self._encode_subbatch(texts[i : i + cur_bs])
                out_chunks.append(vecs)
                trunc_total += t_cnt
                i += cur_bs
            except torch.cuda.OutOfMemoryError:
                if self.device == "cuda":
                    torch.cuda.empty_cache()
                if bs <= 1:
                    raise
                bs = max(1, cur_bs // 2)
                print(f"[{self.spec.key}] CUDA OOM -> reducing batch_size to {bs}", flush=True)

        mat = np.vstack(out_chunks) if out_chunks else np.zeros((0, self.dim), dtype=np.float32)
        return mat, {
            "count": n,
            "truncated_count": trunc_total,
            "truncation_rate": round(trunc_total / max(1, n), 6),
            "final_batch_size": bs,
        }

    def encode_query(self, question: str) -> tuple[np.ndarray, bool]:
        q_txt = f"{self.spec.query_prefix}{question[:1500]}"
        if self.device == "cuda":
            torch.cuda.synchronize()
        vecs, trunc_cnt = self._encode_subbatch([q_txt])
        if self.device == "cuda":
            torch.cuda.synchronize()
        return vecs[0], bool(trunc_cnt > 0)

    def peak_vram_mb(self) -> float:
        if self.device != "cuda":
            return 0.0
        return round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)

    def close(self) -> None:
        del self.model
        if self.device == "cuda":
            torch.cuda.empty_cache()
