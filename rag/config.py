"""Shared settings for rag-lab."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def is_streamlit_cloud() -> bool:
    """Community Cloud clones the repo under /mount/src (read-only)."""
    return Path("/mount/src").exists() or bool(os.environ.get("STREAMLIT_CLOUD"))


def _data_dir(name: str) -> Path:
    if is_streamlit_cloud():
        path = Path("/tmp/rag-lab") / name
    elif name == "chroma_db":
        path = PROJECT_ROOT / "db" / "chroma_db"
    else:
        path = PROJECT_ROOT / name
    path.mkdir(parents=True, exist_ok=True)
    return path


class Settings:
    docs_dir: Path = PROJECT_ROOT / "docs"
    uploads_dir: Path = _data_dir("uploads")
    persist_directory: Path = _data_dir("chroma_db")
    embedding_model: str = "text-embedding-3-small"
    chat_model: str = "gpt-4o"
    chunk_size: int = 1800
    chunk_overlap: int = 100
    embedding_batch_size: int = 32
    retrieval_k: int = 5
    history_retrieval_k: int = 3
    use_memory_store: bool = is_streamlit_cloud()


settings = Settings()
