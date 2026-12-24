"""Grounded question-answering over retrieved PDF chunks."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import os

from openai import OpenAI

from rag.embedder import Embedder
from rag.store import SearchResult, VectorStore

DEFAULT_MODEL = "gpt-4o-mini"
NOT_FOUND_MESSAGE = "I could not find the answer in the provided documents."

SYSTEM_PROMPT = (
    "You are a helpful document assistant. Answer the user's question using ONLY "
    "the provided document excerpts. Do not use outside knowledge or make assumptions. "
    "If the answer is not present in the excerpts, respond clearly that it was not "
    "found in the provided documents."
)


@dataclass(frozen=True)
class QAResult:
    """Answer text paired with the retrieved source chunks."""

    answer: str
    sources: list[SearchResult]


class LLMClient(ABC):
    """Abstract interface for chat completion providers."""

    @abstractmethod
    def complete(self, system_prompt: str, user_prompt: str) -> str:
        """Generate a completion given system and user prompts."""


class OpenAILLM(LLMClient):
    """OpenAI chat completion client reading OPENAI_MODEL (default gpt-4o-mini)."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        temperature: float = 0.0,
    ) -> None:
        resolved_key = api_key or os.getenv("OPENAI_API_KEY")
        if not resolved_key:
            raise ValueError("OPENAI_API_KEY is required for OpenAILLM.")
        self.client = OpenAI(api_key=resolved_key)
        self.model = model or os.getenv("OPENAI_MODEL") or DEFAULT_MODEL
        self.temperature = temperature

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        return (response.choices[0].message.content or "").strip()


def build_prompt(question: str, results: list[SearchResult]) -> tuple[str, str]:
    """Build (system_prompt, user_prompt) containing numbered source excerpts."""
    context_blocks = []
    for i, item in enumerate(results, start=1):
        chunk = item.chunk
        context_blocks.append(
            f"[Source {i}: {chunk.source}, page {chunk.page}]\n{chunk.text}"
        )
    context = "\n\n".join(context_blocks)
    user_prompt = (
        f"Context excerpts:\n{context}\n\n"
        f"Question: {question}\n"
        "Answer based only on the context excerpts above."
    )
    return SYSTEM_PROMPT, user_prompt


def answer_question(
    question: str,
    embedder: Embedder,
    store: VectorStore,
    llm: LLMClient,
    top_k: int = 4,
) -> QAResult:
    """Retrieve top-k chunks and generate a grounded answer."""
    if len(store) == 0:
        return QAResult(answer=NOT_FOUND_MESSAGE, sources=[])

    query_vec = embedder.embed_query(question)
    results = store.search(query_vec, top_k=top_k)
    if not results:
        return QAResult(answer=NOT_FOUND_MESSAGE, sources=[])

    system_prompt, user_prompt = build_prompt(question, results)
    answer = llm.complete(system_prompt, user_prompt)
    return QAResult(answer=answer, sources=results)
