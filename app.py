"""rag-lab — Streamlit document Q&A app."""

from __future__ import annotations

from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage

from rag.config import settings
from rag.ingest import ingest_documents, load_uploaded_texts, vectorstore_exists
from rag.qa import answer_question

load_dotenv()

EXAMPLE_QUESTIONS = [
    ("How much did Microsoft pay to acquire GitHub?", "Microsoft.txt"),
    ("Who founded SpaceX, and in which year?", "SpaceX.txt"),
    ("When was Google founded?", "Google.txt"),
    ("Where is Nvidia headquartered?", "Nvidia.txt"),
    ("Who founded Tesla?", "Tesla.txt"),
]

st.set_page_config(
    page_title="rag-lab",
    page_icon="📚",
    layout="centered",
)

st.title("rag-lab")
st.caption("Ask questions about your documents — ingest once, chat anytime.")

if "messages" not in st.session_state:
    st.session_state.messages = []
if "lc_history" not in st.session_state:
    st.session_state.lc_history = []


def save_upload(uploaded_file) -> Path:
    settings.uploads_dir.mkdir(parents=True, exist_ok=True)
    dest = settings.uploads_dir / uploaded_file.name
    dest.write_bytes(uploaded_file.getvalue())
    return dest


def run_question(prompt: str) -> None:
    if not vectorstore_exists():
        st.warning("Click **Ingest documents** in the sidebar first.")
        return

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving and generating…"):
            try:
                result = answer_question(
                    prompt,
                    chat_history=st.session_state.lc_history,
                )
                st.markdown(result["answer"])
                with st.expander("Sources"):
                    if result["search_query"] != prompt:
                        st.caption(f"Search query used: {result['search_query']}")
                    for i, src in enumerate(result["sources"], 1):
                        st.markdown(f"**{i}. `{src['source']}`**")
                        st.text(
                            src["content"][:500]
                            + ("…" if len(src["content"]) > 500 else "")
                        )

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": result["answer"],
                        "sources": result["sources"],
                    }
                )
                st.session_state.lc_history.extend(
                    [
                        HumanMessage(content=prompt),
                        AIMessage(content=result["answer"]),
                    ]
                )
            except Exception as exc:
                st.error(str(exc))


with st.sidebar:
    st.header("Documents")
    st.write(f"Sample docs folder: `{settings.docs_dir.name}/`")
    if settings.docs_dir.exists():
        sample_files = sorted(p.name for p in settings.docs_dir.glob("*.txt"))
        st.write(", ".join(sample_files) if sample_files else "No .txt files yet.")

    uploads = st.file_uploader(
        "Upload extra .txt files",
        type=["txt"],
        accept_multiple_files=True,
    )

    rebuild = st.checkbox("Rebuild vector store from scratch", value=True)

    if st.button("Ingest documents", type="primary", use_container_width=True):
        with st.spinner("Chunking, embedding, and storing…"):
            try:
                extra = []
                if uploads:
                    pairs = []
                    for f in uploads:
                        save_upload(f)
                        text = f.getvalue().decode("utf-8", errors="replace")
                        pairs.append((f.name, text))
                    extra = load_uploaded_texts(pairs)

                summary = ingest_documents(extra_documents=extra or None, rebuild=rebuild)
                st.success(
                    f"Ingested {summary['documents']} docs → "
                    f"{summary['chunks']} chunks ({summary['stored']} stored)."
                )
                st.session_state.messages = []
                st.session_state.lc_history = []
            except Exception as exc:
                st.error(str(exc))

    st.divider()
    ready = vectorstore_exists()
    st.write("Vector store:", "✅ ready" if ready else "⚠️ not built yet")
    if settings.use_memory_store:
        st.caption("Cloud mode: the index is kept in memory. Ingest once each session.")
    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.lc_history = []
        st.rerun()


st.info(
    "**How to try this demo:** click **Ingest documents** in the sidebar, "
    "then pick an example below (or type your own question about Google, "
    "Microsoft, Nvidia, SpaceX, or Tesla)."
)

st.subheader("Example questions")
clicked_example = None
for question, source in EXAMPLE_QUESTIONS:
    if st.button(f"{question}  ·  {source}", use_container_width=True):
        clicked_example = question


for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("Sources"):
                for i, src in enumerate(msg["sources"], 1):
                    st.markdown(f"**{i}. `{src['source']}`**")
                    st.text(src["content"][:500] + ("…" if len(src["content"]) > 500 else ""))


prompt = st.chat_input("Ask about your documents…")
if clicked_example:
    run_question(clicked_example)
elif prompt:
    run_question(prompt)
