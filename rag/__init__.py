"""rag-lab core: ingest documents and answer questions with RAG."""

from rag.config import settings
from rag.ingest import get_vectorstore, ingest_documents, vectorstore_exists
from rag.qa import answer_question

__all__ = [
    "settings",
    "get_vectorstore",
    "ingest_documents",
    "vectorstore_exists",
    "answer_question",
]
