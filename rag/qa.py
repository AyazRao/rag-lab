"""Retrieve relevant chunks and generate grounded answers."""

from __future__ import annotations

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from rag.config import settings
from rag.ingest import get_vectorstore


def get_llm() -> ChatOpenAI:
    return ChatOpenAI(model=settings.chat_model)


def rewrite_question_with_history(
    question: str,
    chat_history: list[BaseMessage],
    llm: ChatOpenAI | None = None,
) -> str:
    """Turn a follow-up into a standalone search query using chat history."""
    if not chat_history:
        return question

    model = llm or get_llm()
    messages = [
        SystemMessage(
            content=(
                "Given the chat history, rewrite the new question to be standalone "
                "and searchable. Just return the rewritten question."
            )
        ),
        *chat_history,
        HumanMessage(content=f"New question: {question}"),
    ]
    result = model.invoke(messages)
    return result.content.strip()


def retrieve_documents(query: str, k: int | None = None):
    db = get_vectorstore()
    retriever = db.as_retriever(search_kwargs={"k": k or settings.retrieval_k})
    return retriever.invoke(query)


def build_answer_prompt(question: str, docs) -> str:
    context = "\n".join(f"- {doc.page_content}" for doc in docs)
    return f"""Based on the following documents, please answer this question: {question}

Documents:
{context}

Please provide a clear, helpful answer using only the information from these documents. If you can't find the answer in the documents, say "I don't have enough information to answer that question based on the provided documents."
"""


def answer_question(
    question: str,
    chat_history: list[BaseMessage] | None = None,
    k: int | None = None,
) -> dict:
    """
    Full RAG turn: rewrite (if history) → retrieve → generate.

    Returns answer text, sources, and the search query used.
    """
    history = chat_history or []
    llm = get_llm()
    search_query = rewrite_question_with_history(question, history, llm=llm)

    retrieval_k = k
    if retrieval_k is None:
        retrieval_k = settings.history_retrieval_k if history else settings.retrieval_k

    docs = retrieve_documents(search_query, k=retrieval_k)
    prompt = build_answer_prompt(question, docs)

    messages = [
        SystemMessage(
            content=(
                "You are a helpful assistant that answers questions based on "
                "provided documents and conversation history."
            )
        ),
        *history,
        HumanMessage(content=prompt),
    ]
    result = llm.invoke(messages)
    answer = result.content

    sources = [
        {
            "source": doc.metadata.get("source", "unknown"),
            "content": doc.page_content,
        }
        for doc in docs
    ]

    return {
        "answer": answer,
        "sources": sources,
        "search_query": search_query,
        "history_messages": [
            HumanMessage(content=question),
            AIMessage(content=answer),
        ],
    }
