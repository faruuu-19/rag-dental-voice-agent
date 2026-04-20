from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ExtensionSettings:
    base_dir: Path
    data_dir: Path
    documents_dir: Path
    index_dir: Path
    crm_db_path: Path
    tools_db_path: Path
    embedding_model_name: str
    embedding_dimension: int
    top_k: int
    retrieval_max_chars_per_chunk: int
    chunk_size_words: int
    chunk_overlap_words: int
    tool_timeout_seconds: float
    read_tool_cache_ttl_seconds: int

    @classmethod
    def from_base_dir(cls, base_dir: Path) -> "ExtensionSettings":
        data_dir = base_dir / "data"
        return cls(
            base_dir=base_dir,
            data_dir=data_dir,
            documents_dir=data_dir / "documents",
            index_dir=data_dir / "index",
            crm_db_path=data_dir / "crm.sqlite",
            tools_db_path=data_dir / "tools.sqlite",
            embedding_model_name=os.getenv("EMBEDDING_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2"),
            embedding_dimension=int(os.getenv("EMBEDDING_DIMENSION", "384")),
            top_k=int(os.getenv("RAG_TOP_K", "4")),
            retrieval_max_chars_per_chunk=int(os.getenv("RETRIEVAL_MAX_CHARS_PER_CHUNK", "700")),
            chunk_size_words=int(os.getenv("CHUNK_SIZE_WORDS", "180")),
            chunk_overlap_words=int(os.getenv("CHUNK_OVERLAP_WORDS", "30")),
            tool_timeout_seconds=float(os.getenv("TOOL_TIMEOUT_SECONDS", "4")),
            read_tool_cache_ttl_seconds=int(os.getenv("READ_TOOL_CACHE_TTL_SECONDS", "90")),
        )

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.documents_dir.mkdir(parents=True, exist_ok=True)
        self.index_dir.mkdir(parents=True, exist_ok=True)
