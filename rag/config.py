"""Shared settings for rag-lab."""

from __future__ import annotations

import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _writable_dir(preferred: Path, fallback_name: str) -> Path:
    """Prefer a local path; use /tmp when the repo folder is read-only (Streamlit Cloud)."""
    try:
        preferred.mkdir(parents=True, exist_ok=True)
        probe = preferred / ".write_test"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        return preferred
    except OSError:
        fallback = Path(tempfile.gettempdir()) / "rag-lab" / fallback_name
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback


class Settings:
    docs_dir: Path = PROJECT_ROOT / "docs"
    uploads_dir: Path = _writable_dir(PROJECT_ROOT / "uploads", "uploads")
    persist_directory: Path = _writable_dir(PROJECT_ROOT / "db" / "chroma_db", "chroma_db")
    embedding_model: str = "text-embedding-3-small"
    chat_model: str = "gpt-4o"
    chunk_size: int = 1800
    chunk_overlap: int = 100
    embedding_batch_size: int = 32
    retrieval_k: int = 5
    history_retrieval_k: int = 3


settings = Settings()
