"""Offline BGE reranking with the same pair truncation as the TechQA evaluation."""

import asyncio
from dataclasses import replace
import math
from pathlib import Path
from threading import Lock

from src.rag.reranker import Reranker


class BgeReranker(Reranker):
    def __init__(self, model: str, timeout_s: float):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        if not Path(model).is_dir():
            raise ValueError("RERANKER_MODEL must point to a local BGE directory")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.timeout = timeout_s
        self.lock = Lock()
        self.tokenizer = AutoTokenizer.from_pretrained(
            model, local_files_only=True, trust_remote_code=False
        )
        self.model = (
            AutoModelForSequenceClassification.from_pretrained(
                model,
                local_files_only=True,
                trust_remote_code=False,
                use_safetensors=True,
                dtype=torch.float16 if self.device == "cuda" else torch.float32,
            )
            .to(self.device)
            .eval()
        )

    @property
    def model_name(self):
        return "bge-reranker-v2-m3"

    def score(self, query, texts):
        import torch

        result = []
        with self.lock, torch.inference_mode():
            for start in range(0, len(texts), 4):
                batch = texts[start : start + 4]
                inputs = self.tokenizer(
                    [query] * len(batch),
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                )
                result.extend(
                    self.model(**inputs.to(self.device)).logits.flatten().float().tolist()
                )
        if not all(map(math.isfinite, result)):
            raise ValueError("Nonfinite reranking score")
        return result

    async def rerank(self, *, query, chunks, top_n):
        scores = await asyncio.wait_for(
            asyncio.to_thread(self.score, query, [c.text for c in chunks]), self.timeout
        )
        ranked = [replace(c, score=s) for c, s in zip(chunks, scores, strict=True)]
        return sorted(ranked, key=lambda c: -c.score)[:top_n]
