# Hybrid RAG Knowledge Assistant

A full-stack Retrieval-Augmented Generation (RAG) web application that indexes multi-page PDF documents and answers user queries with **two-stage retrieval**, **conversation-aware query rewriting**, **real-time SSE streaming**, and **inline page-level citations**.

## Architecture

```text
PDF Upload ──▶ Sliding-Window Chunker (pypdf) ──▶ bge-small-en Embeddings ──▶ ChromaDB
                                                                                │
User Query ──▶ History Query Rewriter (Gemini) ──▶ Top-10 Vector Search ────────┘
                                                        │
                                                        ▼
Streamed Answer + Citations ◀── Gemini 3.5 Flash-Lite ◀── Top-3 Cross-Encoder Rerank