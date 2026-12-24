"""PDF text extraction preserving page numbers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from pypdf import PdfReader


@dataclass(frozen=True)
class PageDocument:
    """Extracted text for a single PDF page."""

    text: str
    source: str
    page: int


def load_pdf(
    file_or_path: str | Path | BinaryIO,
    source_name: str | None = None,
) -> list[PageDocument]:
    """Load a PDF and return one PageDocument per non-empty page (1-indexed)."""
    if isinstance(file_or_path, (str, Path)):
        path = Path(file_or_path)
        name = source_name or path.name
        reader = PdfReader(str(path))
    else:
        name = source_name or getattr(file_or_path, "name", "uploaded.pdf")
        reader = PdfReader(file_or_path)

    pages: list[PageDocument] = []
    for index, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        cleaned = " ".join(raw_text.split())
        if cleaned:
            pages.append(PageDocument(text=cleaned, source=name, page=index))
    return pages
