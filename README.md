# Hybrid RAG Knowledge Assistant

[![Live Demo](https://img.shields.io/badge/Live_Demo-Launch_App-10b981?style=for-the-badge&logo=fastapi&logoColor=white)](YOUR_LIVE_URL_HERE)
![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector_Store-ff6f00?style=for-the-badge)
![Gemini](https://img.shields.io/badge/Gemini_API-Streaming_SSE-4285F4?style=for-the-badge&logo=google&logoColor=white)

> **Live Demo:** [ http://127.0.0.1:8000]( http://127.0.0.1:8000) *(Active during live walkthroughs via VS Code Dev Tunnels; follow the Quickstart below to run locally in under 2 minutes.)*

A full-stack **Hybrid Retrieval-Augmented Generation (RAG)** workspace built to answer complex questions across multi-page PDF documents with high retrieval precision, real-time token streaming, and strict page-level source citations.

---

## Key Features

* **Two-Stage Hybrid Retrieval Pipeline:** Combines fast dense vector retrieval (`BAAI/bge-small-en-v1.5` via ChromaDB) with a neural Cross-Encoder re-ranker (`cross-encoder/ms-marco-MiniLM-L-6-v2`) to score query-document pairs jointly and surface the highest-relevance context chunks.
* **Conversation-Aware Query Rewriting:** Automatically resolves follow-up pronouns and multi-turn references into standalone search queries before retrieval.
* **Sliding-Window PDF Ingestion:** Extracts text page-by-page with `pypdf`, splits content into overlapping chunks with document and page metadata, and indexes them into a persistent local ChromaDB vector store.
* **Strict Citation & Anti-Hallucination Guardrails:** Enforces inline source attribution (`[filename.pdf - Page X]`) and refuses to extrapolate beyond verified document context.
* **Real-Time SSE Streaming & Multi-Theme UI:** Streams responses token-by-token via Server-Sent Events (SSE) into a clean, responsive HTML/JS interface with Markdown rendering, one-click response copying, and theme switching.

---

## System Architecture

```text
PDF Upload ──▶ Sliding-Window Chunker (Page Metadata) ──▶ BAAI/bge-small-en-v1.5 ──▶ ChromaDB
                                                                                        │
User Query ──▶ History Query Rewriter ──▶ Top-K Dense Search ──▶ Cross-Encoder Re-Ranker ──▶ Gemini API (SSE Stream)
