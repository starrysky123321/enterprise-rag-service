#!/usr/bin/env python3
"""Parallel resumable offline BGE-small-en-v15 embedding builder for all 28,481 TechQA docs.

Uses 4 isolated CPU processes (OMP_NUM_THREADS=4 each) with length-sorted batching
(mathematically identical normalized CLS vectors, ~3x faster on CPU) and verifies SHA256.
Writes the exact cache format expected by eval/public_rag/common.py.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

BGE_SNAPSHOT = Path(
    "/root/.cache/huggingface/hub/models--BAAI--bge-small-en-v1.5/"
    "snapshots/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
)
BGE_EXPECTED_SHA256 = "3c9f31665447c8911517620762200d2245a2518d6e7208acc78cd9db317e21ad"
DATA_DIR = Path("/usr/agent/Antigravity-PublicRAG-data/techqa")
CACHE_PREFIX = Path("/usr/agent/Antigravity-PublicRAG-data/embeddings_cache/techqa_bge_small_en_v15")


def verify_bge() -> dict:
    sf = BGE_SNAPSHOT / "model.safetensors"
    h = hashlib.sha256()
    with sf.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    actual = h.hexdigest()
    if actual != BGE_EXPECTED_SHA256:
        raise ValueError(f"SHA256 mismatch: {actual}")
    st = sf.stat()
    return {
        "snapshot": str(BGE_SNAPSHOT),
        "size_bytes": st.st_size,
        "allocated_bytes": st.st_blocks * 512,
        "sha256": actual,
        "verified": True,
    }


def _worker_embed_parts(tasks: list[tuple[int, int, list[str], str]]) -> int:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["OMP_NUM_THREADS"] = "4"
    os.environ["MKL_NUM_THREADS"] = "4"
    sys.modules["scipy"] = None

    import torch
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(str(BGE_SNAPSHOT), local_files_only=True)
    model = AutoModel.from_pretrained(
        str(BGE_SNAPSHOT), local_files_only=True, trust_remote_code=False
    ).eval()

    done = 0
    with torch.no_grad():
        for start, end, texts, out_path_str in tasks:
            out_path = Path(out_path_str)
            if out_path.exists():
                arr = np.load(out_path)
                if arr.shape[0] == (end - start):
                    done += end - start
                    continue
            # Sort by char length to minimize padding waste, then restore original order
            order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
            vecs = np.zeros((len(texts), 384), dtype=np.float32)
            bs = 64
            for i in range(0, len(order), bs):
                idxs = order[i : i + bs]
                batch = [texts[j] for j in idxs]
                enc = tok(batch, padding=True, truncation=True, max_length=512, return_tensors="pt")
                out = model(**enc).last_hidden_state[:, 0]
                normed = torch.nn.functional.normalize(out, p=2, dim=-1).numpy().astype(np.float32)
                for row_k, orig_j in enumerate(idxs):
                    vecs[orig_j] = normed[row_k]
            np.save(out_path, vecs)
            done += end - start
            print(f"[precache] saved {out_path.name} ({end - start} docs)", flush=True)
    return done


def main() -> None:
    bge_meta = verify_bge()
    npy_path = CACHE_PREFIX.with_suffix(".npy")
    meta_path = CACHE_PREFIX.with_suffix(".meta.json")
    part_dir = CACHE_PREFIX.parent / f"{CACHE_PREFIX.name}_parts"
    part_dir.mkdir(parents=True, exist_ok=True)

    corpus_dir = DATA_DIR / "corpus" / "corpus"
    if not corpus_dir.exists():
        corpus_dir = DATA_DIR / "corpus"
    files = sorted((p for p in corpus_dir.rglob("*") if p.is_file()), key=lambda p: p.name)
    doc_ids = [p.name for p in files]

    if npy_path.exists() and meta_path.exists():
        m = json.loads(meta_path.read_text(encoding="utf-8"))
        if m.get("count") == len(doc_ids) and m.get("doc_ids_head") == doc_ids[:5]:
            print(f"[precache] Already cached: {npy_path}", flush=True)
            return

    t0 = perf_counter()
    doc_texts = [p.read_text(encoding="utf-8", errors="replace").strip()[:2400] for p in files]
    chunk_size = 1024
    all_tasks: list[tuple[int, int, list[str], str]] = []
    part_files: list[Path] = []
    for start in range(0, len(doc_ids), chunk_size):
        end = min(len(doc_ids), start + chunk_size)
        pf = part_dir / f"part_{start:06d}_{end:06d}.npy"
        part_files.append(pf)
        all_tasks.append((start, end, doc_texts[start:end], str(pf)))

    num_workers = 4
    buckets = [all_tasks[i::num_workers] for i in range(num_workers)]
    print(f"[precache] Embedding {len(doc_ids)} TechQA docs across {num_workers} parallel workers...", flush=True)
    with ProcessPoolExecutor(max_workers=num_workers) as pool:
        list(pool.map(_worker_embed_parts, buckets))

    mat = np.vstack([np.load(pf) for pf in part_files]).astype(np.float32)
    assert mat.shape == (len(doc_ids), 384), f"Unexpected shape: {mat.shape}"
    np.save(npy_path, mat)
    elapsed = round(perf_counter() - t0, 2)
    meta = {
        "count": len(doc_ids),
        "dim": 384,
        "doc_ids_head": doc_ids[:5],
        "build_seconds": elapsed,
        "workers": num_workers,
        "model": bge_meta,
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[precache] DONE {mat.shape} in {elapsed}s -> {npy_path}", flush=True)


if __name__ == "__main__":
    main()
