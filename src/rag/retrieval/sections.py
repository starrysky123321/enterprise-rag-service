"""Diversify already authorized hits and prefer diagnosis sections within each source."""

from __future__ import annotations

import re
from dataclasses import replace

from src.rag.models import RetrievedChunk

_FIX = re.compile(
    r"(?im)^\s*(?:resolution|solution|workaround|resolving the problem|解决方案|处理方法|修复步骤)"
)
_CAUSE = re.compile(r"(?im)^\s*(?:root cause|cause|diagnosing the problem|原因|根因|故障分析)")
_WHY = re.compile(r"(?i)\b(?:why|cause|reason)\b|原因|为什么")


def select_sections(
    query: str, hits: list[RetrievedChunk], *, budget: int = 10_000
) -> list[RetrievedChunk]:
    """Keep original citation IDs. Never expand outside the filtered retrieval pool."""
    groups: dict[str, list[RetrievedChunk]] = {}
    for hit in hits:
        if hit.doc_id in groups or len(groups) < 5:
            groups.setdefault(hit.doc_id, []).append(hit)
    cue = _CAUSE if _WHY.search(query) else _FIX
    anchors = [group[0] for group in groups.values()]
    extra = []
    for group in groups.values():
        matches = [hit for hit in group[1:] if cue.search(hit.text)]
        if matches:
            extra.append(matches[0])
    selected: list[RetrievedChunk] = []
    for hit in anchors + extra:
        remaining = budget - int(bool(selected))
        if remaining <= 0:
            break
        body = hit.text[: min(remaining, 2000)]
        if body:
            selected.append(replace(hit, text=body))
            budget = remaining - len(body)
    return selected
