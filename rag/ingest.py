"""Load documents, chunk them, and store embeddings in Chroma."""

from __future__ import annotations

import shutil
from pathlib import Path

import chromadb
from langchain_chroma import Chroma
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import CharacterTextSplitter

from rag.config import settings

_MEMORY_STORE: Chroma | None = None


def get_embeddings() -> OpenAIEmbeddings:
    return OpenAIEmbeddings(
        model=settings.embedding_model,
        chunk_size=settings.embedding_batch_size,
    )


def vectorstore_exists() -> bool:
    if _MEMORY_STORE is not None:
        return True
    persist = settings.persist_directory
    if not persist.exists():
        return False
    return any(path.name != ".write_test" for path in persist.iterdir())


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
    global _MEMORY_STORE
    _MEMORY_STORE = None
    if settings.persist_directory.exists():
        shutil.rmtree(settings.persist_directory, ignore_errors=True)


def _add_in_batches(vectorstore: Chroma, chunks: list[Document]) -> None:
    batch_size = settings.embedding_batch_size
    for i in range(0, len(chunks), batch_size):
        vectorstore.add_documents(chunks[i : i + batch_size])


def _memory_vectorstore(chunks: list[Document]) -> Chroma:
    global _MEMORY_STORE
    client = chromadb.EphemeralClient()
    vectorstore = Chroma(
        client=client,
        embedding_function=get_embeddings(),
        collection_name="rag_lab",
        collection_metadata={"hnsw:space": "cosine"},
    )
    _add_in_batches(vectorstore, chunks)
    _MEMORY_STORE = vectorstore
    return vectorstore


def _disk_vectorstore(chunks: list[Document]) -> Chroma:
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
    if rest:
        _add_in_batches(vectorstore, rest)
    return vectorstore


def create_vector_store(chunks: list[Document], rebuild: bool = False) -> Chroma:
    if rebuild:
        clear_vectorstore()

    if not chunks:
        raise ValueError("No chunks to store. Add .txt files under docs/ and ingest again.")

    if settings.use_memory_store:
        return _memory_vectorstore(chunks)

    try:
        return _disk_vectorstore(chunks)
    except Exception as exc:
        message = str(exc).lower()
        if "readonly" in message or "1032" in message:
            return _memory_vectorstore(chunks)
        raise


def get_vectorstore() -> Chroma:
    if _MEMORY_STORE is not None:
        return _MEMORY_STORE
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
        "persist_directory": "memory" if settings.use_memory_store else str(settings.persist_directory),
    }
