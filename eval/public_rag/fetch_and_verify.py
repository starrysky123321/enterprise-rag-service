#!/usr/bin/env python3
"""Anonymous read-only downloader & integrity verifier for TechQA-RAG-Eval and MetaRAG (dev only).

Strictly downloads ONLY authorized public data/card/manifest files:
  - nvidia/TechQA-RAG-Eval: README.md, train.json, corpus.zip
  - MapleBi/MetaRAG_Cross-Issue_OSSQA: README.md, MANIFEST.sha256, data/queries/dev.jsonl, data/corpus/corpus.jsonl
  (MetaRAG test split is intentionally NOT downloaded or read.)
"""
from __future__ import annotations

import hashlib
import json
import stat
import urllib.request
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

if __package__:
    from . import eval_paths as paths
else:
    import eval_paths as paths

DATA_ROOT = paths.DATA
RESULTS_ROOT = paths.REPORTS / "public_rag"
MAX_ZIP_UNCOMPRESSED_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB safety cap

TECHQA_REPO = "nvidia/TechQA-RAG-Eval"
METARAG_REPO = "MapleBi/MetaRAG_Cross-Issue_OSSQA"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_json(url: str) -> dict[str, Any]:
    req = urllib.request.Request(url, headers={"User-Agent": "SupportDesk-PublicRAG-Eval/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def download_file(url: str, dest: Path) -> dict[str, Any]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists() or dest.stat().st_size == 0:
        req = urllib.request.Request(url, headers={"User-Agent": "SupportDesk-PublicRAG-Eval/1.0"})
        tmp = dest.with_suffix(dest.suffix + ".part")
        with urllib.request.urlopen(req, timeout=300) as resp, tmp.open("wb") as out:
            while True:
                buf = resp.read(1 << 20)
                if not buf:
                    break
                out.write(buf)
        tmp.replace(dest)
    return {
        "path": str(dest),
        "url": url,
        "size_bytes": dest.stat().st_size,
        "sha256": sha256_file(dest),
    }


def safe_extract_zip(zip_path: Path, target_dir: Path, max_bytes: int = MAX_ZIP_UNCOMPRESSED_BYTES) -> dict[str, Any]:
    """Safely inspect and extract a zip archive (blocks path traversal, absolute paths, symlinks, zip bombs)."""
    target_dir = target_dir.resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    total_size = 0
    file_count = 0
    dir_count = 0

    with zipfile.ZipFile(zip_path, "r") as zf:
        infos = zf.infolist()
        for info in infos:
            member = info.filename
            if member.startswith("/") or member.startswith("\\") or ".." in Path(member).parts:
                raise ValueError(f"Unsafe zip member path rejected: {member}")
            # Reject symlinks (POSIX mode stored in upper 16 bits of external_attr)
            unix_mode = (info.external_attr >> 16) & 0xFFFF
            if stat.S_ISLNK(unix_mode):
                raise ValueError(f"Unsafe symlink in zip rejected: {member}")
            resolved = (target_dir / member).resolve()
            if target_dir not in resolved.parents and resolved != target_dir:
                raise ValueError(f"Zip member escapes target_dir: {member}")
            total_size += info.file_size
            if total_size > max_bytes:
                raise ValueError(f"Zip uncompressed size exceeds safety cap {max_bytes} bytes")
            if info.is_dir():
                dir_count += 1
            else:
                file_count += 1

        # Only extract if not already extracted with same file count
        existing_files = sum(1 for p in target_dir.rglob("*") if p.is_file())
        if existing_files != file_count:
            zf.extractall(target_dir)

    return {
        "zip_path": str(zip_path),
        "extract_dir": str(target_dir),
        "file_count": file_count,
        "dir_count": dir_count,
        "uncompressed_bytes": total_size,
        "safety_checks_passed": True,
    }


def parse_manifest_sha256(path: Path) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) >= 2:
            digest = parts[0].strip()
            rel = parts[-1].lstrip("*./")
            mapping[rel] = digest
    return mapping


def main() -> None:
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)

    print("[fetch] Querying HuggingFace metadata for TechQA-RAG-Eval & MetaRAG...", flush=True)
    techqa_meta = fetch_json(f"https://huggingface.co/api/datasets/{TECHQA_REPO}")
    metarag_meta = fetch_json(f"https://huggingface.co/api/datasets/{METARAG_REPO}")

    techqa_sha = techqa_meta["sha"]
    metarag_sha = metarag_meta["sha"]

    # 1. TechQA-RAG-Eval
    techqa_dir = DATA_ROOT / "techqa"
    techqa_files: dict[str, Any] = {}
    for rel in ("README.md", "train.json", "corpus.zip"):
        url = f"https://huggingface.co/datasets/{TECHQA_REPO}/resolve/{techqa_sha}/{rel}"
        print(f"[fetch] TechQA: {rel} ...", flush=True)
        techqa_files[rel] = download_file(url, techqa_dir / rel)

    print("[fetch] Safe-extracting TechQA corpus.zip...", flush=True)
    zip_info = safe_extract_zip(techqa_dir / "corpus.zip", techqa_dir / "corpus")

    # 2. MetaRAG_Cross-Issue_OSSQA (DEV + CORPUS + MANIFEST ONLY — TEST SEALED!)
    metarag_dir = DATA_ROOT / "metarag"
    metarag_files: dict[str, Any] = {}
    for rel in ("README.md", "MANIFEST.sha256", "data/queries/dev.jsonl", "data/corpus/corpus.jsonl"):
        url = f"https://huggingface.co/datasets/{METARAG_REPO}/resolve/{metarag_sha}/{rel}"
        print(f"[fetch] MetaRAG: {rel} ...", flush=True)
        metarag_files[rel] = download_file(url, metarag_dir / rel)

    manifest = parse_manifest_sha256(metarag_dir / "MANIFEST.sha256")
    manifest_checks: dict[str, Any] = {}
    for rel in ("data/queries/dev.jsonl", "data/corpus/corpus.jsonl"):
        expected = manifest.get(rel)
        actual = metarag_files[rel]["sha256"]
        manifest_checks[rel] = {
            "expected_sha256": expected,
            "actual_sha256": actual,
            "matched": expected == actual if expected else None,
        }

    inventory = {
        "generated_at": datetime.now(UTC).isoformat(),
        "datasets": {
            "techqa_rag_eval": {
                "repo_id": TECHQA_REPO,
                "commit_sha": techqa_sha,
                "card_data": techqa_meta.get("cardData", {}),
                "tags": techqa_meta.get("tags", []),
                "files": techqa_files,
                "corpus_zip_extract": zip_info,
            },
            "metarag_cross_issue_ossqa": {
                "repo_id": METARAG_REPO,
                "commit_sha": metarag_sha,
                "card_data": metarag_meta.get("cardData", {}),
                "tags": metarag_meta.get("tags", []),
                "test_split_sealed": True,
                "files": metarag_files,
                "manifest_verification": manifest_checks,
            },
        },
    }

    inv_path = RESULTS_ROOT / "inventory.json"
    inv_path.write_text(json.dumps(inventory, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[fetch] Wrote {inv_path}", flush=True)
    print(json.dumps({
        "techqa_sha": techqa_sha,
        "techqa_zip_files": zip_info["file_count"],
        "techqa_zip_bytes": zip_info["uncompressed_bytes"],
        "metarag_sha": metarag_sha,
        "metarag_manifest_checks": manifest_checks,
    }, indent=2))


if __name__ == "__main__":
    main()
