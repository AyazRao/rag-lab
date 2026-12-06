# Hybrid search & reranking (notes)

These ideas sit on top of the basic RAG app in `app.py`.

## Hybrid search
Combine **dense** retrieval (embeddings / Chroma) with **sparse** retrieval (BM25 keyword scores).

Typical flow:
1. Run BM25 over your chunks → ranked list A  
2. Run vector similarity → ranked list B  
3. Fuse A and B (often with **RRF**, see `03_reciprocal_rank_fusion.py`)  
4. Send the fused top-k chunks to the LLM

Useful when exact names, IDs, or rare terms matter (BM25) *and* paraphrases matter (embeddings).

## Reranking
After retrieval, score the candidate chunks again with a **cross-encoder / reranker** model (query + chunk together). Keep the new top-k for generation.

Useful when your first-pass retriever returns many near-misses and you want higher precision before answering.

## How this fits rag-lab
- **App:** single dense retriever + chat (`app.py`)  
- **Lessons:** multi-query and RRF show how to improve recall/ranking without changing the UI  
- Next experiments: BM25 + RRF hybrid, then optional Cohere/cross-encoder rerank
