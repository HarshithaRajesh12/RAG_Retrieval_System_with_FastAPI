# RAG Retrieval API (FastAPI + Sentence Transformers)

## Overview

This project implements the **retrieval layer of a Retrieval-Augmented Generation (RAG) system** using:

- FastAPI (REST API layer)
- Sentence Transformers (`all-mpnet-base-v2`)
- PyTorch (vector similarity search)
- Precomputed text chunk embeddings (stored in CSV)

The system performs **semantic search** over embedded text chunks and returns the top-k most relevant results for a given query.

---

## What This Project Does

1. Loads precomputed text chunks and their embeddings from a CSV file.
2. Converts stored embedding strings back into NumPy arrays.
3. Transforms embeddings into PyTorch tensors.
4. Accepts a user query via FastAPI.
5. Converts the query into an embedding.
6. Computes similarity between query embedding and stored embeddings.
7. Returns the top-k most relevant text chunks.

This is the **retriever component** of a RAG architecture.

---

## Architecture Flow
```
User Query
   ↓
SentenceTransformer Embedding
   ↓
Vector Similarity Search (PyTorch)
   ↓
Top-K Selection
   ↓
Return Relevant Text Chunks
```

---

## Project Structure
```
project-root/
├── app.py                         # Retrieval logic (embedding loading + similarity search)
├── endpoints.py                   # FastAPI application
└── text_chunks_and_embeddings_df.csv
```

