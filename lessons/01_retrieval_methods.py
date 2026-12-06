"""
Lesson: retrieval methods
Compare top-k similarity search vs MMR (diversity-aware) retrieval.

Run from project root after ingesting docs in the app:
    python lessons/01_retrieval_methods.py
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

from rag.config import settings

load_dotenv()

QUERY = "How much did Microsoft pay to acquire GitHub?"


def main() -> None:
    db = Chroma(
        persist_directory=str(settings.persist_directory),
        embedding_function=OpenAIEmbeddings(model=settings.embedding_model),
        collection_metadata={"hnsw:space": "cosine"},
    )

    print(f"Query: {QUERY}\n")

    print("=== Similarity search (k=3) ===")
    docs = db.as_retriever(search_kwargs={"k": 3}).invoke(QUERY)
    for i, doc in enumerate(docs, 1):
        print(f"\nDocument {i}:\n{doc.page_content[:300]}…\n")

    print("=" * 60)
    print("=== MMR (relevance + diversity) ===")
    docs = db.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 3, "fetch_k": 10, "lambda_mult": 0.5},
    ).invoke(QUERY)
    for i, doc in enumerate(docs, 1):
        print(f"\nDocument {i}:\n{doc.page_content[:300]}…\n")


if __name__ == "__main__":
    main()
