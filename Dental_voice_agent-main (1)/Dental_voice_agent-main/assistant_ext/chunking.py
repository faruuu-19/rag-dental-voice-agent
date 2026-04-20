from __future__ import annotations

from pathlib import Path

from assistant_ext.schemas import IndexedChunk


def read_document_title(path: Path, text: str) -> str:
    first_line = text.splitlines()[0].strip() if text else ""
    if first_line.startswith("#"):
        return first_line.lstrip("#").strip()
    return path.stem.replace("_", " ").title()


def chunk_document(
    path: Path,
    text: str,
    chunk_size_words: int,
    chunk_overlap_words: int,
) -> list[IndexedChunk]:
    body_text = text
    lines = text.splitlines()
    if lines and lines[0].strip().startswith("#"):
        body_text = "\n".join(lines[1:]).strip()
    words = body_text.split()
    if not words:
        return []

    title = read_document_title(path, text)
    step = max(1, chunk_size_words - chunk_overlap_words)
    chunks: list[IndexedChunk] = []

    for index, start in enumerate(range(0, len(words), step)):
        window = words[start : start + chunk_size_words]
        if not window:
            continue
        chunks.append(
            IndexedChunk(
                chunk_id=f"{path.stem}-{index}",
                source=path.name,
                title=title,
                text=" ".join(window),
            )
        )
        if start + chunk_size_words >= len(words):
            break

    return chunks
