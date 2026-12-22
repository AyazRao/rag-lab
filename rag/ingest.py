"""Load documents, chunk them, and store embeddings in Chroma."""

from __future__ import annotations

import shutil
from pathlib import Path

from langchain_chroma import Chroma
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import CharacterTextSplitter

from rag.config import settings


def get_embeddings() -> OpenAIEmbeddings:
    return OpenAIEmbeddings(
        model=settings.embedding_model,
        chunk_size=settings.embedding_batch_size,
    )


def vectorstore_exists() -> bool:
    return settings.persist_directory.exists() and any(settings.persist_directory.iterdir())


def load_documents(docs_path: str | Path | None = None) -> list[Document]:
    path = Path(docs_path) if docs_path else settings.docs_dir
    if not path.exists():
        raise FileNotFoundError(f"Documents directory not found: {path}")

    loader = DirectoryLoader(
        path=str(path),
        glob="*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
    )
    documents = loader.load()
    if not documents:
        raise FileNotFoundError(f"No .txt files found in {path}")
    return documents


def load_uploaded_texts(files: list[tuple[str, str]]) -> list[Document]:
    """Build documents from (filename, text) pairs uploaded in the UI."""
    documents: list[Document] = []
    for filename, text in files:
        documents.append(
            Document(page_content=text, metadata={"source": f"upload/{filename}"})
        )
    return documents


def split_documents(
    documents: list[Document],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[Document]:
    splitter = CharacterTextSplitter(
        chunk_size=chunk_size or settings.chunk_size,
        chunk_overlap=chunk_overlap if chunk_overlap is not None else settings.chunk_overlap,
    )
    return splitter.split_documents(documents)


def clear_vectorstore() -> None:
    if settings.persist_directory.exists():
        shutil.rmtree(settings.persist_directory, ignore_errors=True)


def create_vector_store(chunks: list[Document], rebuild: bool = False) -> Chroma:
    if rebuild:
        clear_vectorstore()

    if not chunks:
        raise ValueError("No chunks to store. Add .txt files under docs/ and ingest again.")

    settings.persist_directory.mkdir(parents=True, exist_ok=True)
    embeddings = get_embeddings()
    batch_size = settings.embedding_batch_size
    first, rest = chunks[:batch_size], chunks[batch_size:]

    vectorstore = Chroma.from_documents(
        documents=first,
        embedding=embeddings,
        persist_directory=str(settings.persist_directory),
        collection_metadata={"hnsw:space": "cosine"},
    )
    for i in range(0, len(rest), batch_size):
        vectorstore.add_documents(rest[i : i + batch_size])
    return vectorstore


def get_vectorstore() -> Chroma:
    if not vectorstore_exists():
        raise FileNotFoundError(
            "No vector store found. Ingest documents first (use the app sidebar or run ingest)."
        )
    return Chroma(
        persist_directory=str(settings.persist_directory),
        embedding_function=get_embeddings(),
        collection_metadata={"hnsw:space": "cosine"},
    )


def ingest_documents(
    docs_path: str | Path | None = None,
    extra_documents: list[Document] | None = None,
    rebuild: bool = True,
) -> dict:
    """Ingest docs folder (+ optional uploads) into Chroma. Returns a short summary."""
    documents = load_documents(docs_path)
    if extra_documents:
        documents.extend(extra_documents)

    chunks = split_documents(documents)
    vectorstore = create_vector_store(chunks, rebuild=rebuild)
    count = vectorstore._collection.count()

    return {
        "documents": len(documents),
        "chunks": len(chunks),
        "stored": count,
        "persist_directory": str(settings.persist_directory),
    }
