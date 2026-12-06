"""
Lesson: multi-query retrieval
Ask the LLM for query variations, then search with each one.

Run from project root after ingesting docs:
    python lessons/02_multi_query_retrieval.py
"""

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


class QueryVariations(BaseModel):
    queries: list[str] = Field(description="3 alternative search queries")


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
        f"""Generate 3 different variations of this query that would help retrieve relevant documents:

Original query: {ORIGINAL_QUERY}

Return 3 alternative queries that rephrase or approach the same question from different angles."""
    )

    print("Query variations:")
    for i, q in enumerate(response.queries, 1):
        print(f"  {i}. {q}")

    retriever = db.as_retriever(search_kwargs={"k": 3})
    for i, query in enumerate(response.queries, 1):
        print(f"\n=== Results for variation {i}: {query} ===")
        docs = retriever.invoke(query)
        for j, doc in enumerate(docs, 1):
            print(f"\nDoc {j}: {doc.page_content[:150]}…")


if __name__ == "__main__":
    main()
