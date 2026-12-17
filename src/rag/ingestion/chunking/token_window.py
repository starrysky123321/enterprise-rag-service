from __future__ import annotations

from src.rag.ingestion.chunking.base import ChunkingStrategy
from src.rag.models import RAGChunk


class TokenWindowChunkingStrategy(ChunkingStrategy):
    """Use offsets from a local tokenizer; never reconstruct text from token IDs."""

    def __init__(self, tokenizer_file: str) -> None:
        from tokenizers import Tokenizer

        self._tokenizer = Tokenizer.from_file(tokenizer_file)
        self._tokenizer.no_truncation()
        self._tokenizer.no_padding()

    @property
    def name(self) -> str:
        return "token_window"

    def chunk(
        self,
        *,
        text: str,
        doc_id: str,
        source: str,
        chunk_size: int,
        chunk_overlap: int,
        page_number: int | None = None,
    ) -> list[RAGChunk]:
        if not 0 <= chunk_overlap < chunk_size:
            raise ValueError("Expected 0 <= chunk_overlap < chunk_size")
        text = text.strip()
        if not text:
            return []
        offsets = self._tokenizer.encode(text, add_special_tokens=False).offsets
        if not offsets:
            raise ValueError("Tokenizer returned no offsets for non-empty input")
        chunks: list[RAGChunk] = []
        for start in range(0, len(offsets), chunk_size - chunk_overlap):
            end = min(start + chunk_size, len(offsets))
            left = offsets[start][0] if start else 0
            right = offsets[end - 1][1] if end < len(offsets) else len(text)
            chunks.append(
                RAGChunk(
                    doc_id=doc_id,
                    chunk_id=f"chunk-{len(chunks)}",
                    source=source,
                    text=text[left:right],
                    page_number=page_number,
                    chunking_strategy=self.name,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                )
            )
            if end == len(offsets):
                break
        return chunks
