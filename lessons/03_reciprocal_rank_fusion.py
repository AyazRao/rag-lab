"""
Lesson: reciprocal rank fusion (RRF)
Fuse rankings from multi-query retrieval into one ranked list.

Score for a chunk at position p in a list: 1 / (k + p), summed across lists.

Run from project root after ingesting docs:
    python lessons/03_reciprocal_rank_fusion.py
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from pydantic import BaseModel, Field

from rag.config import settings

load_dotenv()

ORIGINAL_QUERY = "How does Tesla make money?"
RRF_K = 60


class QueryVariations(BaseModel):
    queries: list[str] = Field(description="3 alternative search queries")


def reciprocal_rank_fusion(chunk_lists, k: int = RRF_K):
    rrf_scores: dict[str, float] = defaultdict(float)
    unique_chunks = {}

    for chunks in chunk_lists:
        for position, chunk in enumerate(chunks, 1):
            key = chunk.page_content
            unique_chunks[key] = chunk
            rrf_scores[key] += 1 / (k + position)

    return sorted(
        ((unique_chunks[content], score) for content, score in rrf_scores.items()),
        key=lambda item: item[1],
        reverse=True,
    )


def main() -> None:
    embedding_model = OpenAIEmbeddings(model=settings.embedding_model)
    llm = ChatOpenAI(model=settings.chat_model, temperature=0)
    db = Chroma(
        persist_directory=str(settings.persist_directory),
        embedding_function=embedding_model,
        collection_metadata={"hnsw:space": "cosine"},
    )

    print(f"Original query: {ORIGINAL_QUERY}\n")
    structured = llm.with_structured_output(QueryVariations)
    response = structured.invoke(
        f"Generate 3 search-query variations for: {ORIGINAL_QUERY}"
    )
    variations = response.queries
    for i, q in enumerate(variations, 1):
        print(f"  {i}. {q}")

    retriever = db.as_retriever(search_kwargs={"k": 5})
    result_lists = [retriever.invoke(q) for q in variations]
    fused = reciprocal_rank_fusion(result_lists)

    print("\n=== Top documents after RRF ===")
    for rank, (doc, score) in enumerate(fused[:5], 1):
        print(f"\n#{rank} (RRF={score:.4f})")
        print(doc.page_content[:220] + "…")


if __name__ == "__main__":
    main()
