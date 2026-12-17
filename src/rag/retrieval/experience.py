"""Stateless ranking. The trusted ticket backend supplies only authorized cases."""

from __future__ import annotations

from collections import OrderedDict
from hashlib import sha256
import math
from pathlib import Path
import re
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]
ScopeText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)]


def resolved_experience_model(provider_name: str, model_name: str) -> str:
    provider = (provider_name or "").strip().lower()
    raw = (model_name or "").strip()
    if "/" in raw or "\\" in raw:
        raw = Path(raw).name or raw
    slug = re.sub(r"[^A-Za-z0-9._:-]+", "_", f"{provider}:{raw}").strip("_")
    if not slug:
        raise ValueError("Could not derive experience model identifier")
    return slug


class Candidate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(min_length=1, max_length=64)
    text: Text


class RankRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: Text
    candidates: list[Candidate] = Field(max_length=100)

    @model_validator(mode="after")
    def unique(self):
        if len({c.id for c in self.candidates}) != len(self.candidates):
            raise ValueError("duplicate case")
        return self


def unit(vector):
    length = math.hypot(*vector)
    if not length or not math.isfinite(length):
        raise ValueError("invalid embedding")
    return [x / length for x in vector]


class CaseEncoder:
    """Bounded, process-local document vectors. Callers still supply the full eligible set.

    Only used under the case endpoint's single inference slot. No case IDs, raw text
    or search results are retained, and query vectors are always freshly computed.
    """

    def __init__(self, provider, capacity: int = 512):
        self.provider = provider
        self.cache: OrderedDict[bytes, list[float]] = OrderedDict()
        self.capacity = capacity

    async def embed_query(self, query):
        return await self.provider.embed_query(query)

    async def embed_documents(self, texts):
        keys = [sha256(text.encode()).digest() for text in texts]
        missing = {
            key: text for key, text in zip(keys, texts, strict=True) if key not in self.cache
        }
        batch = {key: self.cache[key] for key in keys if key in self.cache}
        if missing:
            vectors = await self.provider.embed_documents(list(missing.values()))
            batch.update(zip(missing, vectors, strict=True))
        for key, vector in batch.items():
            self.cache[key] = vector
            self.cache.move_to_end(key)
            if len(self.cache) > self.capacity:
                self.cache.popitem(last=False)
        return [batch[key] for key in keys]


async def score_cases(provider, payload: RankRequest):
    if not payload.candidates:
        return []
    query = unit(await provider.embed_query(payload.query))
    vectors = await provider.embed_documents([c.text for c in payload.candidates])
    scores = []
    for case, vector in zip(payload.candidates, vectors, strict=True):
        cosine = math.fsum(a * b for a, b in zip(query, unit(vector), strict=True))
        scores.append({"id": case.id, "score": max(-1.0, min(1.0, cosine))})
    return sorted(scores, key=lambda item: -item["score"])


class ExperienceIndexPayload(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    ticket_id: int = Field(alias="ticketId", gt=0)
    business_version: int = Field(alias="businessVersion", ge=0)
    solution_revision: int = Field(alias="solutionRevision", ge=0, default=0)
    operation: Literal["UPSERT", "DELETE"]
    workspace_id: str | None = Field(alias="workspaceId", default=None, max_length=128)
    product: str | None = Field(default=None, max_length=128)
    product_version: str | None = Field(alias="productVersion", default=None, max_length=128)
    text: str | None = Field(default=None, max_length=2000)

    @model_validator(mode="after")
    def validate_operation_fields(self):
        if self.operation == "UPSERT":
            for field_name in ("workspace_id", "product", "product_version", "text"):
                value = getattr(self, field_name)
                if value is None or not value.strip():
                    raise ValueError(f"{field_name} is required and must be non-blank for UPSERT")
        return self


class ExperienceSearchPayload(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    workspace_id: ScopeText = Field(alias="workspaceId")
    product: ScopeText
    product_version: ScopeText = Field(alias="productVersion")
    query: Text
    top_k: int = Field(alias="topK", ge=1, le=200, default=50)
    exclude_ticket_id: int | None = Field(alias="excludeTicketId", gt=0, default=None)
    model: str | None = Field(default=None, max_length=160)
