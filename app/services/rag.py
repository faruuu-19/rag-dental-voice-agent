from __future__ import annotations

import asyncio
import json
import math
import re
from pathlib import Path
from typing import Iterable

import numpy as np

from app.config import Settings
from app.schemas import IndexedChunk, RetrievalHit
from app.services.chunking import chunk_document


class LocalEmbedder:
    def __init__(self, model_name: str, dimension: int) -> None:
        self.model_name = model_name
        self.dimension = dimension
        self._encoder = None
        self._mode = "hashing"
        try:
            from sentence_transformers import SentenceTransformer

            self._encoder = SentenceTransformer(model_name)
            self.dimension = int(self._encoder.get_sentence_embedding_dimension())
            self._mode = "sentence-transformers"
        except Exception:
            self._encoder = None

    def encode_texts(self, texts: Iterable[str]) -> np.ndarray:
        text_list = list(texts)
        if not text_list:
            return np.zeros((0, self.dimension), dtype=np.float32)
        if self._encoder is not None:
            vectors = self._encoder.encode(text_list, normalize_embeddings=True, show_progress_bar=False)
            return np.asarray(vectors, dtype=np.float32)
        return np.asarray([self._hash_embed(text) for text in text_list], dtype=np.float32)

    def _hash_embed(self, text: str) -> np.ndarray:
        vector = np.zeros(self.dimension, dtype=np.float32)
        for token in re.findall(r"[a-z0-9]+", text.lower()):
            vector[hash(token) % self.dimension] += 1.0
        norm = float(np.linalg.norm(vector))
        if norm:
            vector /= norm
        return vector


class Retriever:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.embedder = LocalEmbedder(settings.embedding_model_name, settings.embedding_dimension)
        self._embeddings: np.ndarray | None = None
        self._chunks: list[IndexedChunk] = []
        self._query_cache: dict[str, np.ndarray] = {}

    @property
    def index_path(self) -> Path:
        return self.settings.index_dir / "embeddings.npz"

    @property
    def metadata_path(self) -> Path:
        return self.settings.index_dir / "chunks.json"

    async def ensure_index(self) -> int:
        self.settings.index_dir.mkdir(parents=True, exist_ok=True)
        if self.index_path.exists() and self.metadata_path.exists():
            await self.load()
            return len(self._chunks)
        return await self.rebuild()

    async def rebuild(self) -> int:
        # POST /api/reindex can be the first thing that touches this directory,
        # so it may not exist yet.
        self.settings.index_dir.mkdir(parents=True, exist_ok=True)
        chunks = await asyncio.to_thread(self._collect_chunks)
        if not chunks:
            self._embeddings = np.zeros((0, self.embedder.dimension), dtype=np.float32)
            self._chunks = []
            np.savez_compressed(self.index_path, embeddings=self._embeddings)
            self.metadata_path.write_text("[]", encoding="utf-8")
            return 0

        embeddings = await asyncio.to_thread(self.embedder.encode_texts, [chunk.text for chunk in chunks])
        await asyncio.to_thread(np.savez_compressed, self.index_path, embeddings=embeddings)
        self.metadata_path.write_text(
            json.dumps([chunk.model_dump() for chunk in chunks], indent=2),
            encoding="utf-8",
        )
        self._embeddings = embeddings
        self._chunks = chunks
        self._query_cache.clear()
        return len(chunks)

    async def load(self) -> None:
        data = await asyncio.to_thread(np.load, self.index_path)
        self._embeddings = np.asarray(data["embeddings"], dtype=np.float32)
        self._chunks = [IndexedChunk.model_validate(item) for item in json.loads(self.metadata_path.read_text(encoding="utf-8"))]

    async def retrieve(self, query: str, top_k: int | None = None) -> list[RetrievalHit]:
        if self._embeddings is None:
            await self.ensure_index()
        if self._embeddings is None or not len(self._chunks):
            return []

        top_k = top_k or self.settings.top_k
        query_vector = await self._embed_query(query)
        scores = np.dot(self._embeddings, query_vector)
        if not np.isfinite(scores).all():
            scores = np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)

        top_indices = np.argsort(scores)[::-1][:top_k]
        hits: list[RetrievalHit] = []
        for idx in top_indices:
            score = float(scores[idx])
            if math.isclose(score, 0.0, abs_tol=1e-8):
                continue
            chunk = self._chunks[int(idx)]
            hits.append(
                RetrievalHit(
                    source=chunk.source,
                    title=chunk.title,
                    chunk_id=chunk.chunk_id,
                    text=chunk.text[: self.settings.retrieval_max_chars_per_chunk].strip(),
                    score=score,
                )
            )
        return hits

    def _collect_chunks(self) -> list[IndexedChunk]:
        chunks: list[IndexedChunk] = []
        for path in sorted(self.settings.documents_dir.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in {".md", ".txt", ".html"}:
                continue
            text = path.read_text(encoding="utf-8")
            chunks.extend(
                chunk_document(
                    path=path,
                    text=text,
                    chunk_size_words=self.settings.chunk_size_words,
                    chunk_overlap_words=self.settings.chunk_overlap_words,
                )
            )
        return chunks

    async def _embed_query(self, query: str) -> np.ndarray:
        cached = self._query_cache.get(query)
        if cached is not None:
            return cached
        vector = (await asyncio.to_thread(self.embedder.encode_texts, [query]))[0]
        if len(self._query_cache) >= 128:
            first_key = next(iter(self._query_cache))
            self._query_cache.pop(first_key, None)
        self._query_cache[query] = vector
        return vector
