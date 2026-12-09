# RAGLab — From Basic RAG to Advanced Retrieval Systems

A hands-on, from-scratch **Retrieval-Augmented Generation (RAG)** learning project built with **Python** and **FastAPI** — deliberately implemented **without LangChain or LlamaIndex** so you can see and understand every internal step.

---

## Learning Objectives

1. Understand why each stage of a RAG pipeline exists and what breaks if you remove it.
2. Trace how raw PDF bytes become searchable vectors and grounded LLM answers.
3. Build a clean, modular FastAPI backend using plain Python, Pydantic, PyPDF/PyMuPDF, Sentence Transformers, ChromaDB, and Ollama.

---

## Complete RAG Architecture

```mermaid
flowchart TD
    subgraph Indexing["1. Indexing Pipeline (Offline / Upload)"]
        PDF["PDF Document Upload"] --> Extract["PDF Text Extraction (Page Numbers Preserved)"]
        Extract --> Chunk["Manual Text Splitter (Chunk Size + Overlap)"]
        Chunk --> EmbedDoc["Embedding Model (Sentence Transformers)"]
        EmbedDoc --> Store["ChromaDB Vector Store (Vectors + Text + Metadata)"]
    end

    subgraph Querying["2. Query & Generation Pipeline (Online / Chat)"]
        Q["User Question"] --> EmbedQ["Embedding Model (Same Vector Space)"]
        EmbedQ --> Search["Similarity Search in ChromaDB (Top-K)"]
        Store -.-> Search
        Search --> Context["Retrieved Chunks + Page Citations"]
        Context --> Prompt["Manual Prompt Construction (Context + Question)"]
        Q --> Prompt
        Prompt --> LLM["Local LLM via Ollama"]
        LLM --> Resp["Grounded Answer + Source References"]
    end
```

---

## Project Structure

```text
RAG_LAB/
├── app/
│   ├── main.py                  # FastAPI application entry point & /health
│   ├── core/
│   │   └── config.py            # Environment-backed configuration (Pydantic Settings)
│   ├── routes/
│   │   ├── document.py          # Document endpoints (upload, list, delete)
│   │   └── chat.py              # RAG chat endpoint
│   ├── services/
│   │   ├── document_loader.py   # PDF text extraction
│   │   ├── text_splitter.py     # Manual chunking with overlap
│   │   ├── embedding.py         # Sentence Transformers wrapper
│   │   ├── vector_store.py      # ChromaDB storage & similarity search
│   │   └── retrieval.py         # Manual query -> retrieve flow
│   └── schemas/
│       └── chat.py              # Pydantic request/response schemas
├── documents/                   # Locally saved uploaded PDFs
├── chroma_db/                   # Persistent ChromaDB storage
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

---

## Incremental Build Progress

We are building RAGLab step by step and verifying each stage before moving on:

- [x] **Stage 1:** Project structure, configuration, and FastAPI startup (`GET /health`)
- [ ] **Stage 2:** Document upload (`POST /documents/upload`, `GET /documents`, `DELETE /documents/{id}`)
- [ ] **Stage 3:** PDF text extraction with page numbers
- [ ] **Stage 4:** Manual text chunking (chunk size & overlap)
- [ ] **Stage 5:** Embeddings with Sentence Transformers
- [ ] **Stage 6:** Vector storage with ChromaDB
- [ ] **Stage 7:** Manual retrieval (`query -> embedding -> top_k chunks`)
- [ ] **Stage 8:** Ollama LLM integration & complete `/chat` RAG pipeline

---

## Setup & Running on Windows (PowerShell)

### 1. Create and activate a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

> If PowerShell blocks script execution, you can run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or invoke `.\.venv\Scripts\python.exe` directly.

### 2. Install dependencies

```powershell
pip install -r requirements.txt
```

### 3. Configure environment variables (optional)

```powershell
Copy-Item .env.example .env
```

### 4. Start FastAPI with Uvicorn

```powershell
uvicorn app.main:app --reload
```

### 5. Verify Stage 1 in your browser or terminal

- **Swagger UI:** Open http://127.0.0.1:8000/docs and execute `GET /health`.
- **PowerShell check:**

```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8000/health"
```

Expected response:

```json
{
  "status": "ok",
  "app_name": "RAGLab",
  "version": "0.1.0"
}
```

---

## Component Deep Dives

*(Each component's full 7-part learning guide will be added here as we build and verify it.)*

### Stage 1: FastAPI Application & Configuration (`app/main.py`, `app/core/config.py`)

1. **What does this component do?**
   `config.py` loads environment settings (`.env` and defaults) into a typed Python `Settings` object. `main.py` creates the FastAPI web server, ensures local storage folders (`documents/` and `chroma_db/`) exist at startup, and exposes `GET /health`.
2. **Why do we need it?**
   Every RAG pipeline needs an API boundary to receive PDFs and questions, plus a single place for settings (chunk sizes, model names, folder paths) so configuration never gets buried inside business logic.
   - *Analogy:* `config.py` is the building's electrical breaker panel (labeled switches in one box), and `main.py` is the front reception desk that checks the building is open before routing visitors to the right department.
3. **How does it work internally?**
   `pydantic-settings` reads environment variables and `.env` at import time and validates their types. FastAPI uses the `lifespan` async context manager to run directory creation once before accepting HTTP traffic, then serves auto-generated OpenAPI documentation at `/docs`.
4. **What input does it receive?**
   Optional environment variables (or `.env` values) on startup, and HTTP requests from clients (such as `GET /health`).
5. **What output does it produce?**
   A typed `settings` object for the rest of the app, initialized `documents/` and `chroma_db/` directories on disk, and JSON HTTP responses (e.g., `HealthResponse`).
6. **Which other components use it?**
   All routes (`routes/`) and services (`services/`) will import `settings` from `app.core.config` and register onto the `app` instance in `app.main`.
7. **What happens if we remove it?**
   Without `main.py`, there is no HTTP API or Swagger UI. Without `config.py`, paths, model names, and keys would be hardcoded across multiple files and break easily across machines.

---

## Future Roadmap (Not Implemented Yet)

### Level 2 — Intermediate
- Metadata filtering
- Advanced chunking
- Hybrid search
- BM25
- Reranking
- Conversation memory
- Retrieval evaluation

### Level 3 — Advanced
- Query rewriting
- Multi-query retrieval
- Parent-child retrieval
- Contextual retrieval
- HyDE
- Self-RAG
- Corrective RAG
- Graph RAG
- Agentic RAG

### Level 4 — Production / Extreme
- Multimodal RAG
- Large-scale vector databases
- Distributed retrieval
- Knowledge graphs
- Adaptive retrieval
- Advanced evaluation
- Hallucination detection
- Access control
- Production monitoring
- Performance optimization
