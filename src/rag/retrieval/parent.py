"""Version-scoped parent expansion, preserving source chunk IDs."""

from dataclasses import replace
import re

from src.rag.retrieval.sections import _CAUSE, _FIX, _WHY


def blend(anchors, reranked):
    ranks = {c.doc_id: i for i, c in enumerate(reranked, 1)}
    if len(ranks) != len(anchors) or any(c.doc_id not in ranks for c in anchors):
        raise ValueError("Incomplete document reranking")
    ordered = sorted(
        enumerate(anchors, 1), key=lambda p: -(0.5 / (10 + p[0]) + 0.5 / (10 + ranks[p[1].doc_id]))
    )
    # Keep the original dense and RRF scores for downstream relevance checks.
    return [item for _, item in ordered]


async def authorized_parents(store, hits, filters):
    parents = {}
    for hit in hits:
        if (
            hit.doc_id in parents
            or filters is None
            or not filters.allowed_doc_ids
            or not filters.matches(hit)
        ):
            continue
        chunks = await store.list_chunks(doc_id=hit.doc_id)
        allowed = [
            c
            for c in chunks
            if c.doc_id == hit.doc_id
            and filters.matches(c)
            and (
                c.product_name,
                c.product_version,
                c.knowledge_space_id,
                c.department,
                c.visibility,
            )
            == (
                hit.product_name,
                hit.product_version,
                hit.knowledge_space_id,
                hit.department,
                hit.visibility,
            )
        ]
        allowed.sort(key=lambda c: int(m.group()) if (m := re.search(r"\d+$", c.chunk_id)) else 0)
        if any(c.chunk_id == hit.chunk_id and c.text == hit.text for c in allowed):
            parents[hit.doc_id] = allowed
    return parents


def passages(anchors, parents):
    out = []
    for hit in anchors:
        group = parents.get(hit.doc_id)
        if group and group[0].chunk_id != hit.chunk_id:
            hit = replace(hit, text=group[0].text[:350] + " " + hit.text)
        out.append(hit)
    return out


def expand(query, anchors, parents, budget=10000):
    cue = _CAUSE if _WHY.search(query) else _FIX
    lanes = [[], [], [], []]
    for hit in anchors:
        lanes[0].append(hit)
        group = parents.get(hit.doc_id, [])
        pos = next((i for i, c in enumerate(group) if c.chunk_id == hit.chunk_id), None)
        if pos is None:
            continue
        for lane, index in [(1, pos + 1), (3, pos - 1)]:
            if 0 <= index < len(group):
                lanes[lane].append((hit, group[index]))
        match = next((c for c in group if cue.search(c.text) and c.chunk_id != hit.chunk_id), None)
        if match:
            lanes[2].append((hit, match))

    selected = []
    seen = set()
    for lane, entries in enumerate(lanes):
        for entry in entries:
            if not lane:
                item = entry
            else:
                hit, c = entry
                item = replace(
                    hit,
                    chunk_id=c.chunk_id,
                    text=c.text,
                    source=c.source,
                    page_number=c.page_number,
                    retrieval_sources=("parent",),
                    score=0.0,
                    raw_scores={},
                )
            key = item.doc_id, item.chunk_id
            if key in seen:
                continue
            remaining = budget - int(bool(selected))
            if remaining <= 0:
                return selected
            text = item.text[: min(remaining, 2000)]
            if text:
                seen.add(key)
                selected.append(replace(item, text=text))
                budget = remaining - len(text)
    return selected
