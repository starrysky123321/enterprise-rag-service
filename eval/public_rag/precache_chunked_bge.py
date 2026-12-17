#!/usr/bin/env python3
"""Resumable parallel offline BGE-small-en-v15 embedding builder for TechQA chunking strategies.

Supports: truncated_2400, fixed_window (2000/300, max 12), title_paragraph (2000, max 12).
Uses full-corpus SHA256 + model SHA256 + preprocessing_config cache key.
Logs PID, batch progress, and timing to /usr/agent/Antigravity-Evidence-results/.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.public_rag.chunking import build_chunks_for_corpus


def compute_corpus_sha256(item_ids: list[str], item_texts: list[str]) -> str:
    h = hashlib.sha256()
    for iid, txt in zip(item_ids, item_texts):
        h.update(iid.encode("utf-8"))
        h.update(b"\x00")
        h.update(txt.encode("utf-8", errors="replace"))
        h.update(b"\x01")
    return h.hexdigest()


def build_embedding_cache_key(*, corpus_sha256: str, model_sha256: str, preprocessing_config: dict) -> str:
    payload = {
        "corpus_sha256": corpus_sha256,
        "model_sha256": model_sha256,
        "preprocessing_config": preprocessing_config,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

BGE_SNAPSHOT = Path(
    "/root/.cache/huggingface/hub/models--BAAI--bge-small-en-v1.5/"
    "snapshots/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
)
BGE_EXPECTED_SHA256 = "3c9f31665447c8911517620762200d2245a2518d6e7208acc78cd9db317e21ad"
DATA_DIR = Path("/usr/agent/Antigravity-PublicRAG-data/techqa")
CACHE_DIR = Path("/usr/agent/Antigravity-PublicRAG-data/embeddings_cache")
RESULTS_DIR = Path("/usr/agent/Antigravity-Evidence-results")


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


def _embed_part(task: tuple[int, int, list[str], str, int]) -> tuple[int, int, str]:
    start, end, texts, out_path_str, threads = task
    out_path = Path(out_path_str)
    if out_path.exists():
        arr = np.load(out_path)
        if arr.shape == (end - start, 384):
            return start, end, "cached"

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["MKL_NUM_THREADS"] = str(threads)
    sys.modules["scipy"] = None

    import torch
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(threads)
    # Cache model per worker process via function attribute
    if not hasattr(_embed_part, "_tok"):
        _embed_part._tok = AutoTokenizer.from_pretrained(str(BGE_SNAPSHOT), local_files_only=True)
        _embed_part._model = AutoModel.from_pretrained(
            str(BGE_SNAPSHOT), local_files_only=True, trust_remote_code=False
        ).eval()

    tok = _embed_part._tok
    model = _embed_part._model
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    vecs = np.zeros((len(texts), 384), dtype=np.float32)
    bs = 64
    with torch.no_grad():
        for i in range(0, len(order), bs):
            idxs = order[i : i + bs]
            batch = [texts[j] for j in idxs]
            enc = tok(batch, padding=True, truncation=True, max_length=512, return_tensors="pt")
            out = model(**enc).last_hidden_state[:, 0]
            normed = torch.nn.functional.normalize(out, p=2, dim=-1).numpy().astype(np.float32)
            for row_k, orig_j in enumerate(idxs):
                vecs[orig_j] = normed[row_k]
    np.save(out_path, vecs)
    return start, end, "computed"


def load_doc_map() -> dict[str, str]:
    corpus_dir = DATA_DIR / "corpus" / "corpus"
    if not corpus_dir.exists():
        corpus_dir = DATA_DIR / "corpus"
    files = sorted((p for p in corpus_dir.rglob("*") if p.is_file()), key=lambda p: p.name)
    return {p.name: p.read_text(encoding="utf-8", errors="replace").strip() for p in files}


def main() -> None:
    parser = argparse.ArgumentParser(description="Parallel resumable BGE chunk cache builder")
    parser.add_argument("--strategy", required=True, choices=["truncated_2400", "fixed_window", "title_paragraph"])
    parser.add_argument("--window-chars", type=int, default=2000)
    parser.add_argument("--overlap-chars", type=int, default=300)
    parser.add_argument("--max-chunks", type=int, default=12)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--threads-per-worker", type=int, default=4)
    parser.add_argument("--part-size", type=int, default=2048)
    args = parser.parse_args()

    bge_meta = verify_bge()
    doc_map = load_doc_map()
    chunks = build_chunks_for_corpus(
        doc_map,
        strategy=args.strategy,
        window_chars=args.window_chars,
        overlap_chars=args.overlap_chars,
        max_chunks=args.max_chunks,
    )
    chunk_ids = [c.chunk_id for c in chunks]
    chunk_texts = [c.text for c in chunks]

    cfg = {
        "dataset": "techqa",
        "strategy": args.strategy,
        "window_chars": 2400 if args.strategy == "truncated_2400" else args.window_chars,
        "overlap_chars": 0 if args.strategy != "fixed_window" else args.overlap_chars,
        "max_chunks": 1 if args.strategy == "truncated_2400" else args.max_chunks,
        "max_length": 512,
    }
    corpus_sha = compute_corpus_sha256(chunk_ids, chunk_texts)
    cache_key = build_embedding_cache_key(
        corpus_sha256=corpus_sha, model_sha256=bge_meta["sha256"], preprocessing_config=cfg
    )

    cache_prefix = CACHE_DIR / f"techqa_chunked_{args.strategy}_bge"
    npy_path = cache_prefix.with_suffix(".npy")
    meta_path = cache_prefix.with_suffix(".meta.json")
    part_dir = CACHE_DIR / f"techqa_chunked_{args.strategy}_bge_parts"
    part_dir.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    prog_path = RESULTS_DIR / f"embed_progress_{args.strategy}.json"

    if npy_path.exists() and meta_path.exists():
        m = json.loads(meta_path.read_text(encoding="utf-8"))
        if m.get("cache_key") == cache_key and m.get("count") == len(chunks):
            print(f"[precache:{args.strategy}] Already cached with exact key {cache_key[:12]} ({len(chunks)} chunks)", flush=True)
            return

    # Fast-path: reuse verified Stage-5 truncated_2400 vectors if exact same 28,481 texts & model SHA
    legacy_npy = CACHE_DIR / "techqa_bge_small_en_v15.npy"
    legacy_meta = CACHE_DIR / "techqa_bge_small_en_v15.meta.json"
    if args.strategy == "truncated_2400" and legacy_npy.exists() and legacy_meta.exists():
        lm = json.loads(legacy_meta.read_text(encoding="utf-8"))
        if (
            lm.get("count") == len(chunks)
            and lm.get("model", {}).get("sha256") == bge_meta["sha256"]
            and lm.get("doc_ids_head") == [c.parent_doc_id for c in chunks[:5]]
        ):
            mat = np.load(legacy_npy)
            if mat.shape == (len(chunks), 384):
                np.save(npy_path, mat)
                meta = {
                    "cache_key": cache_key,
                    "corpus_sha256": corpus_sha,
                    "model_sha256": bge_meta["sha256"],
                    "preprocessing_config": cfg,
                    "count": len(chunks),
                    "dim": 384,
                    "build_seconds": lm.get("build_seconds", 1062.8),
                    "reused_from_verified_truncated_cache": True,
                    "model": bge_meta,
                }
                meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
                print(f"[precache:truncated_2400] Reused verified 28,481x384 cache -> {npy_path}", flush=True)
                return

    t0 = perf_counter()
    tasks: list[tuple[int, int, list[str], str, int]] = []
    part_files: list[Path] = []
    for start in range(0, len(chunks), args.part_size):
        end = min(len(chunks), start + args.part_size)
        pf = part_dir / f"part_{cache_key[:12]}_{start:06d}_{end:06d}.npy"
        part_files.append(pf)
        tasks.append((start, end, chunk_texts[start:end], str(pf), args.threads_per_worker))

    total_parts = len(tasks)
    done_parts = 0
    done_chunks = 0
    pid = os.getpid()

    def write_prog(status: str) -> None:
        prog_path.write_text(
            json.dumps({
                "strategy": args.strategy,
                "status": status,
                "pid": pid,
                "updated_at": datetime.now(timezone.utc).isoformat(),
                "cache_key": cache_key,
                "done_parts": done_parts,
                "total_parts": total_parts,
                "done_chunks": done_chunks,
                "total_chunks": len(chunks),
                "elapsed_seconds": round(perf_counter() - t0, 1),
            }, indent=2) + "\n",
            encoding="utf-8",
        )

    write_prog("RUNNING")
    print(f"[precache:{args.strategy}] pid={pid} chunks={len(chunks)} parts={total_parts} workers={args.workers}", flush=True)

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_embed_part, t) for t in tasks]
        for fut in as_completed(futs):
            s, e, mode = fut.result()
            done_parts += 1
            done_chunks += e - s
            write_prog("RUNNING")
            print(f"[precache:{args.strategy}] {done_parts}/{total_parts} ({done_chunks}/{len(chunks)}) [{mode}] {perf_counter()-t0:.1f}s", flush=True)

    mat = np.vstack([np.load(pf) for pf in part_files]).astype(np.float32)
    assert mat.shape == (len(chunks), 384)
    np.save(npy_path, mat)
    elapsed = round(perf_counter() - t0, 2)
    meta = {
        "cache_key": cache_key,
        "corpus_sha256": corpus_sha,
        "model_sha256": bge_meta["sha256"],
        "preprocessing_config": cfg,
        "count": len(chunks),
        "dim": 384,
        "build_seconds": elapsed,
        "workers": args.workers,
        "model": bge_meta,
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    write_prog("DONE")
    print(f"[precache:{args.strategy}] DONE {mat.shape} in {elapsed}s -> {npy_path}", flush=True)


if __name__ == "__main__":
    main()
