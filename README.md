# rag-lab

Document Q&A app built with **LangChain**, **Chroma**, and **OpenAI**.

Ingest your `.txt` files once, then ask follow-up questions in a Streamlit chat UI. A short `lessons/` folder covers advanced retrieval ideas (multi-query, RRF, hybrid notes).

## Features

- Streamlit chat with conversation-aware retrieval
- One-click ingest (sample `docs/` + optional uploads)
- Source snippets shown with every answer
- Runnable lessons for retrieval techniques

## Setup

```powershell
cd rag-lab
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
```

Put your OpenAI key in `.env`:

```
OPENAI_API_KEY=sk-...
```

## Run the app

```powershell
streamlit run app.py
```

1. Open the sidebar → **Ingest documents** (uses the sample company files in `docs/`)
2. Ask questions in the chat, e.g. *How much did Microsoft pay to acquire GitHub?*
3. Expand **Sources** under an answer to see retrieved chunks

On Streamlit Community Cloud the repo is read-only, so the vector store is written under `/tmp`. After a reboot, click **Ingest documents** again. Put `OPENAI_API_KEY` in Streamlit **Secrets**, not in GitHub.

## Project layout

```
rag-lab/
├── app.py              # Streamlit UI
├── rag/
│   ├── config.py       # paths & model settings
│   ├── ingest.py       # load → chunk → Chroma
│   └── qa.py           # retrieve → answer (+ history)
├── lessons/            # advanced retrieval demos
├── docs/               # sample .txt documents
├── .env.example
└── requirements.txt
```

## Lessons

Ingest documents in the app first (so `db/chroma_db` exists), then from the project root:

```powershell
python lessons/01_retrieval_methods.py
python lessons/02_multi_query_retrieval.py
python lessons/03_reciprocal_rank_fusion.py
```

See `lessons/04_hybrid_search_notes.md` for hybrid search and reranking notes.

## Evaluation

`eval/questions.py` holds 10 questions. Each question names the sample file that contains the answer.

`rag/evaluate.py` checks an answer against that source. It passes only when a run of words from the answer also appears in the source. A refusal does not pass.

```powershell
python -m unittest tests.test_evaluate
python eval/run_eval.py
```

The unit tests do not call the OpenAI API. `run_eval.py` always checks that each expected phrase is in the named file. It asks the model only when `OPENAI_API_KEY` is set. Without a key it does not invent answers.

## Author

**AyazRao** — [github.com/AyazRao](https://github.com/AyazRao)
