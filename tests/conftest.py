"""Offline test doubles and PDF fixture helpers."""

from __future__ import annotations

import hashlib
from pathlib import Path
import re

from pypdf import PdfWriter
from pypdf.generic import (
    DecodedStreamObject,
    DictionaryObject,
    NameObject,
)

from rag.embedder import Embedder
from rag.qa import LLMClient, NOT_FOUND_MESSAGE


class FakeEmbedder(Embedder):
    """Deterministic offline embedder using hashed token frequencies."""

    def __init__(self, dim: int = 64) -> None:
        self.dim = dim

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            bucket = int.from_bytes(digest[:4], "big") % self.dim
            vec[bucket] += 1.0
        return vec

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]


class FakeLLM(LLMClient):
    """Deterministic offline LLM that answers only when context matches the question."""

    def __init__(self, known_keywords: dict[str, str] | None = None) -> None:
        self.known_keywords = known_keywords or {}
        self.last_system_prompt: str = ""
        self.last_user_prompt: str = ""

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        self.last_system_prompt = system_prompt
        self.last_user_prompt = user_prompt

        lowered = user_prompt.lower()
        for keyword, response in self.known_keywords.items():
            if keyword.lower() in lowered:
                return response
        return NOT_FOUND_MESSAGE


def _escape_pdf_text(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def create_sample_pdf(path: Path, pages_text: list[str]) -> Path:
    """Create a multi-page PDF with extractable text using pypdf."""
    writer = PdfWriter()
    font_dict = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    font_ref = writer._add_object(font_dict)

    for text in pages_text:
        page = writer.add_blank_page(width=612, height=792)
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref})}
        )
        escaped = _escape_pdf_text(text)
        stream_data = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")
        content_stream = DecodedStreamObject()
        content_stream.set_data(stream_data)
        content_ref = writer._add_object(content_stream)
        page[NameObject("/Contents")] = content_ref

    with path.open("wb") as f:
        writer.write(f)
    return path
