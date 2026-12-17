"""Optional local Qwen3 retrieval encoder with the Phase04 pooling and query prompt."""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path

from src.rag.embeddings.interface import EmbeddingProvider

QUERY_PREFIX = (
    "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:"
)


class QwenLocalEmbeddingProvider(EmbeddingProvider):
    def __init__(self, model_path: str) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        path = Path(model_path)
        if not path.is_dir():
            raise ValueError("EMBEDDING_MODEL must be a local Qwen3-Embedding directory")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.lock = threading.Lock()
        self.tokenizer = AutoTokenizer.from_pretrained(
            path, local_files_only=True, trust_remote_code=False
        )
        self.tokenizer.padding_side = "left"
        self.model = (
            AutoModel.from_pretrained(
                path,
                local_files_only=True,
                trust_remote_code=False,
                use_safetensors=True,
                dtype=torch.float16 if self.device == "cuda" else torch.float32,
            )
            .to(self.device)
            .eval()
        )

    def _batch(self, texts: list[str]) -> list[list[float]]:
        import torch

        with self.lock, torch.inference_mode():
            batch = self.tokenizer(
                texts, padding=True, truncation=True, max_length=1024, return_tensors="pt"
            )
            hidden = self.model(**batch.to(self.device), use_cache=False).last_hidden_state
            return torch.nn.functional.normalize(hidden[:, -1].float(), dim=-1).cpu().tolist()

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        out = []
        for i in range(0, len(texts), 8):
            out.extend(await asyncio.to_thread(self._batch, texts[i : i + 8]))
        return out

    async def embed_query(self, text: str) -> list[float]:
        vectors = await asyncio.to_thread(self._batch, [QUERY_PREFIX + text[:1500]])
        return vectors[0]
