"""Shared settings for rag-lab."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings:
    docs_dir: Path = PROJECT_ROOT / "docs"
    uploads_dir: Path = PROJECT_ROOT / "uploads"
    persist_directory: Path = PROJECT_ROOT / "db" / "chroma_db"
    embedding_model: str = "text-embedding-3-small"
    chat_model: str = "gpt-4o"
    chunk_size: int = 1000
    chunk_overlap: int = 100
    retrieval_k: int = 5
    history_retrieval_k: int = 3


settings = Settings()
