"""Word-boundary-aware character chunking with overlap."""

from __future__ import annotations

from dataclasses import dataclass

from rag.loader import PageDocument


@dataclass(frozen=True)
class Chunk:
    """A text chunk with source file and page metadata."""

    text: str
    source: str
    page: int
    chunk_index: int


def _find_word_safe_end(text: str, start: int, target_end: int) -> int:
    """Back up target_end to a whitespace boundary so words are not split."""
    if target_end >= len(text):
        return len(text)
    if text[target_end].isspace() or text[target_end - 1].isspace():
        return target_end

    split_at = target_end
    while split_at > start and not text[split_at - 1].isspace():
        split_at -= 1

    # Single word longer than chunk_size: fall back to target_end to ensure progress.
    if split_at <= start:
        return target_end
    return split_at


def _find_word_safe_next_start(text: str, prev_start: int, end: int, overlap: int) -> int:
    """Compute the next chunk start with overlap without landing mid-word."""
    if overlap <= 0:
        return end

    candidate = max(prev_start + 1, end - overlap)
    if candidate >= len(text):
        return len(text)

    if not text[candidate].isspace() and not text[candidate - 1].isspace():
        forward = candidate
        while forward < end and not text[forward].isspace():
            forward += 1
        while forward < end and text[forward].isspace():
            forward += 1
        if prev_start < forward < end:
            return forward

    while candidate < end and text[candidate].isspace():
        candidate += 1
    return candidate if candidate > prev_start else end


def chunk_text(
    text: str,
    source: str,
    page: int,
    chunk_size: int = 1000,
    overlap: int = 150,
    start_index: int = 0,
) -> list[Chunk]:
    """Split text into overlapping chunks without breaking words."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and < chunk_size")

    normalized = " ".join(text.split())
    if not normalized:
        return []

    chunks: list[Chunk] = []
    start = 0
    idx = start_index
    length = len(normalized)

    while start < length:
        target_end = min(start + chunk_size, length)
        end = _find_word_safe_end(normalized, start, target_end)
        piece = normalized[start:end].strip()
        if piece:
            chunks.append(Chunk(text=piece, source=source, page=page, chunk_index=idx))
            idx += 1

        if end >= length:
            break
        start = _find_word_safe_next_start(normalized, start, end, overlap)

    return chunks


def chunk_documents(
    documents: list[PageDocument],
    chunk_size: int = 1000,
    overlap: int = 150,
) -> list[Chunk]:
    """Chunk a list of PageDocument objects while preserving source and page."""
    all_chunks: list[Chunk] = []
    next_index = 0
    for doc in documents:
        doc_chunks = chunk_text(
            text=doc.text,
            source=doc.source,
            page=doc.page,
            chunk_size=chunk_size,
            overlap=overlap,
            start_index=next_index,
        )
        all_chunks.extend(doc_chunks)
        next_index += len(doc_chunks)
    return all_chunks
