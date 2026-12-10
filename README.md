# RAGLab — From Basic RAG to Advanced Retrieval Systems

A hands-on, from-scratch **Retrieval-Augmented Generation (RAG)** learning project built with **Python** and **FastAPI** — deliberately implemented **without LangChain or LlamaIndex** so you can see and understand every internal step.

---

## Learning Objectives

1. Understand why each stage of a RAG pipeline exists and what breaks if you remove it.
2. Trace how raw PDF bytes become searchable vectors and grounded LLM answers.
3. Build a clean, modular FastAPI backend using plain Python, Pydantic, PyMuPDF, Sentence Transformers, ChromaDB, and (next) Ollama.

---

## Complete RAG Architecture

```mermaid
flowchart TD
    subgraph Indexing["1. Indexing Pipeline (Upload Endpoint)"]
        PDF["Streamed PDF Upload (Size Limit + SHA-256 Check)"] --> Extract["Hybrid PDF Extraction (PyMuPDF Native + Tesseract OCR Fallback)"]
        Extract --> Chunk["Manual Text Splitter (Chunk Size + Overlap + Metadata)"]
        Chunk --> EmbedDoc["Batch Embedding (all-MiniLM-L6-v2)"]
        EmbedDoc --> Store["ChromaDB PersistentClient (./chroma_db + Manifest)"]
    end

    subgraph Querying["2. Query & Retrieval Pipeline (Chat / Retrieve)"]
        Q["User Question"] --> EmbedQ["Same Embedding Model (all-MiniLM-L6-v2)"]
        EmbedQ --> Search["ChromaDB Cosine Similarity Search (Top-K)"]
        Store -.-> Search
        Search --> Context["Retrieved Chunks (Doc ID, Filename, Page, Chunk ID, Score)"]
        Context --> Prompt["Manual Prompt Construction (Upcoming Ollama Stage)"]
        Q --> Prompt
        Prompt --> LLM["Local LLM via Ollama (Upcoming Stage)"]
        LLM --> Resp["Grounded Answer + Source References"]
    end
```

---

## Project Structure

```text
RAG_LAB/
├── app/
│   ├── main.py                  # FastAPI entry point, lifespan init, /health, / -> /docs
│   ├── core/
│   │   └── config.py            # Environment-backed Settings (limits, chunking, model, paths)
│   ├── routes/
│   │   ├── document.py          # POST /documents/upload, GET /documents, GET /documents/{id}, DELETE /documents/{id}
│   │   └── chat.py              # POST /chat/retrieve (query embedding + vector retrieval)
│   ├── services/
│   │   ├── document_loader.py   # Streaming-friendly PyMuPDF extraction & scanned PDF detection
│   │   ├── text_splitter.py     # Manual overlapping chunker preserving source metadata
│   │   ├── embedding.py         # Shared SentenceTransformer wrapper with batch encoding
│   │   ├── vector_store.py      # ChromaDB PersistentClient + JSON manifest + batch inserts
│   │   └── retrieval.py         # Manual query embedding -> ChromaDB search
│   └── schemas/
│       ├── document.py          # Upload, status, list, and delete Pydantic schemas
│       └── chat.py              # Retrieval request/response Pydantic schemas
├── documents/                   # Uploaded PDFs saved locally
├── chroma_db/                   # Persistent ChromaDB storage & documents_manifest.json
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

---

## Incremental Build Progress

- [x] **Stage 1:** Project structure, configuration, and FastAPI startup (`GET /health`)
- [x] **Stage 2:** Streaming PDF upload (`POST /documents/upload`), duplicate hash detection, size limits, list (`GET /documents`), status (`GET /documents/{document_id}`), and delete (`DELETE /documents/{document_id}`)
- [x] **Stage 3:** Hybrid PDF extraction (PyMuPDF native text + Tesseract OCR fallback) with page number and extraction method preservation
- [x] **Stage 4:** Manual overlapping text chunking with `document_id`, `filename`, `page`, and `chunk_id` metadata
- [x] **Stage 5:** Batch embeddings with shared `all-MiniLM-L6-v2` model
- [x] **Stage 6:** Persistent ChromaDB storage (`PersistentClient` in `./chroma_db`) across server restarts
- [x] **Stage 7:** Manual retrieval (`POST /chat/retrieve`) using the exact same embedding model
- [ ] **Stage 8:** Local Ollama LLM integration & full `POST /chat` RAG answer generation

---

## Setup & Running on Windows (PowerShell)

### 1. Activate your virtual environment

```powershell
.\venv\Scripts\Activate.ps1
```

> If you created `.venv` instead, activate `.\.venv\Scripts\Activate.ps1` (make sure dependencies are installed into whichever environment you activate).

### 2. Install dependencies

```powershell
pip install -r requirements.txt
```

### 3. Configure environment variables (optional)

```powershell
Copy-Item .env.example .env
```

Key defaults in `.env.example` (tuned for 100–200 MB PDF collections):
- `MAX_UPLOAD_SIZE_MB=250`
- `UPLOAD_STREAM_CHUNK_BYTES=1048576` (1 MB streaming buffer)
- `MAX_PAGES_TO_PROCESS=3` (safe initial test cap; set to `0` to process all pages)
- `TESSERACT_CMD=C:\Program Files\Tesseract-OCR\tesseract.exe`, `OCR_LANGUAGE=eng`, `OCR_DPI=200`
- `CHUNK_SIZE=1000`, `CHUNK_OVERLAP=200`
- `EMBEDDING_MODEL_NAME=all-MiniLM-L6-v2`, `EMBEDDING_BATCH_SIZE=64`
- `CHROMA_DB_DIR=chroma_db`, `CHROMA_UPSERT_BATCH_SIZE=500`

### 4. Start FastAPI with Uvicorn

```powershell
uvicorn app.main:app --reload
```

Open `http://127.0.0.1:8000` (automatically redirects to Swagger UI at `/docs`).

---

## Verifying Everything in Swagger UI

1. **Health & Persistence Config (`GET /health`):**
   - Execute `GET /health` and confirm `embedding_model` is `"all-MiniLM-L6-v2"` and `chroma_persist_dir` points to `...\chroma_db`.
2. **Streamed Upload & Indexing (`POST /documents/upload`):**
   - Click **Try it out**, choose your PDF (e.g., `documents/raw/Oven-docs.pdf`), and **Execute**.
   - While a large PDF indexes, open a second browser tab and call `GET /documents` or `GET /documents/{document_id}` to observe live progress (`extracting` → `chunking` → `embedding` → `storing` → `completed`).
3. **Duplicate Prevention:**
   - Upload the exact same PDF again → returns `409 Conflict` citing the existing `document_id`.
4. **Upload Size Limit:**
   - Set `MAX_UPLOAD_SIZE_MB=1` in `.env`, restart Uvicorn, and upload a larger PDF → streaming aborts immediately with `413 Content Too Large`. (Restore `MAX_UPLOAD_SIZE_MB=250` afterward.)
5. **Scanned & Mixed PDF OCR Fallback:**
   - Upload a scanned or mixed PDF → pages without native text are automatically rendered one at a time at `OCR_DPI=200` and processed with Tesseract OCR (`eng`).
   - Check the response fields `native_text_pages`, `ocr_pages`, `failed_pages`, `partial_indexing`, `total_extracted_characters`, `total_chunks`, and `total_embeddings`.
   - When ready to index all 239 pages of `Oven-docs.pdf`, delete the 3-page partial entry (`DELETE /documents/{document_id}`) and re-upload with `max_pages=0` (or `MAX_PAGES_TO_PROCESS=0` in `.env`).
6. **Semantic Retrieval with Shared Model (`POST /chat/retrieve`):**
   - Send `{"question": "How do I preheat or operate the oven?", "top_k": 3}`.
   - Inspect `embedding_model` (`all-MiniLM-L6-v2`) and `results[]`: verify `document_id`, `document`, `page`, `chunk_id`, `relevance_score`, and `content`.
7. **Persistence Across FastAPI Restarts:**
   - Stop Uvicorn (`Ctrl+C`) and start it again (`uvicorn app.main:app --reload`).
   - Run `GET /health`, `GET /documents`, and `POST /chat/retrieve` without re-uploading — all vectors and metadata remain intact in `./chroma_db`.
8. **Document & Vector Deletion (`DELETE /documents/{document_id}`):**
   - Delete a document using its `document_id`, then call `GET /documents` and `POST /chat/retrieve` to verify its vectors and file are completely removed.

---

## Component Deep Dives

### 1. FastAPI Application & Configuration ([main.py](app/main.py), [config.py](app/core/config.py))
1. **What does it do?** Loads typed settings from `.env` and starts the FastAPI server, initializing storage folders and ChromaDB on boot.
2. **Why do we need it?** Keeps upload limits, chunk sizes, paths, and model names separate from code. *Analogy:* A labeled breaker box for the whole building.
3. **How does it work internally?** `pydantic-settings` validates `.env` values at startup (ensuring `CHUNK_OVERLAP < CHUNK_SIZE`), while FastAPI's `lifespan` initializes `PersistentClient` before handling traffic.
4. **Input:** `.env` / environment variables and HTTP requests.
5. **Output:** Validated `settings` object and HTTP JSON responses.
6. **Used by:** All routes and services.
7. **If removed:** No HTTP API or centralized configuration.

### 2. Streaming Upload & PDF Extraction ([document.py](app/routes/document.py), [document_loader.py](app/services/document_loader.py))
1. **What does it do?** Streams uploaded PDFs to disk in 1 MB chunks while enforcing size limits and hashing content, then extracts text page by page with PyMuPDF.
2. **Why do we need it?** Loading a 200 MB PDF wholly into RAM via `await file.read()` wastes memory; similarly, scanned PDFs contain images rather than selectable text and must be flagged cleanly. *Analogy:* Pouring water through a bucket brigade (1 MB at a time) instead of lifting an entire swimming pool at once.
3. **How does it work internally?** Reads `UPLOAD_STREAM_CHUNK_BYTES` chunks, checks the `%PDF-` signature on byte 0, aborts immediately if `total_bytes > MAX_UPLOAD_SIZE_MB`, computes SHA-256 on the fly, and opens the saved file sequentially via `pymupdf.open(...)`. Pages below `MIN_PAGE_TEXT_CHARS` are tracked as empty/image pages; if zero pages contain text, `ScannedPDFError` reports that OCR is needed.
4. **Input:** Multipart `UploadFile` (`.pdf`).
5. **Output:** Saved PDF on disk + `PDFExtractionResult` (page numbers and cleaned text).
6. **Used by:** `POST /documents/upload` feeds extracted pages into `text_splitter.py`.
7. **If removed:** No PDF ingestion, no page citations, and large or scanned PDFs would crash or fail silently.

### 3. Manual Text Chunking ([text_splitter.py](app/services/text_splitter.py))
1. **What does it do?** Splits each page's text into overlapping windows (`CHUNK_SIZE=1000`, `CHUNK_OVERLAP=200`) while attaching `document_id`, `filename`, `file_hash`, `page`, and `chunk_id`.
2. **Why do we need it?** Embedding models have token limits and perform poorly when a whole 50-page manual is crammed into one vector.
   - *Too small:* Loses surrounding meaning ("It resets after 5 seconds" — what is "It"?).
   - *Too large:* Dilutes the vector with unrelated topics and fills LLM context with noise.
   - *Why overlap?* Repeating the last 200 characters into the next chunk prevents an answer from being sliced cleanly in half at a boundary.
3. **How does it work internally?** Advances a sliding window `[start : end]`, snapping backward to the nearest paragraph, newline, sentence, or space in the second half of the window, then sets `next_start = end - chunk_overlap`.
4. **Input:** `PDFExtractionResult` + `file_hash`.
5. **Output:** List of `DocumentChunk` items (`chunk_id`, `text`, `metadata`).
6. **Used by:** `embedding.py` and `vector_store.py`.
7. **If removed:** Large pages would exceed embedding limits and search results could only point to huge coarse blocks.

### 4. Batch Embeddings ([embedding.py](app/services/embedding.py))
1. **What does it do?** Converts chunk text and user questions into 384-dimensional unit vectors using `all-MiniLM-L6-v2` in fixed batches (`EMBEDDING_BATCH_SIZE=64`).
2. **Why do we need it?** Keyword matching misses synonyms ("turn on oven" vs "preheat appliance"). Processing thousands of chunks from a 100–200 MB PDF in batches keeps RAM steady and lets us report live progress. *Analogy:* Packing boxes onto a truck 64 at a time rather than lifting all 5,000 boxes simultaneously.
3. **How does it work internally?** Lazily loads one thread-safe `SentenceTransformer("all-MiniLM-L6-v2")` instance and encodes normalized vectors (`normalize_embeddings=True`) for both `embed_documents()` and `embed_query()`. Using the **same model** ensures documents and queries live in the exact same vector space.
4. **Input:** Chunk text batches or a single user question.
5. **Output:** Lists of 384 floats per text.
6. **Used by:** `document.py` (indexing) and `retrieval.py` (querying).
7. **If removed:** Semantic similarity search is impossible.

### 5. Persistent ChromaDB Vector Store ([vector_store.py](app/services/vector_store.py))
1. **What does it do?** Stores vectors, original chunk text, and metadata in `./chroma_db` via `chromadb.PersistentClient`, tracks document indexing status in `documents_manifest.json`, prevents duplicates by SHA-256 hash, and deletes document vectors cleanly.
2. **Why do we need it?** In-memory vectors vanish on server restart. Persistent storage makes a 100–200 MB collection reusable instantly after restarts without re-embedding.
3. **How does it work internally?** Uses cosine space (`hnsw:space: cosine`), inserts chunks in batches (`CHROMA_UPSERT_BATCH_SIZE=500`) to avoid SQLite limits, checks `file_hash` before indexing, and runs `collection.delete(where={"document_id": document_id})` on deletion.
4. **Input:** `DocumentChunk` records + embeddings, or query vectors.
5. **Output:** Persisted vectors on disk and ranked similarity matches (`1 - cosine_distance`).
6. **Used by:** `document.py` and `retrieval.py`.
7. **If removed:** Every restart wipes the database and forces re-indexing all PDFs.

### 6. Manual Retrieval ([retrieval.py](app/services/retrieval.py), [chat.py](app/routes/chat.py))
1. **What does it do?** Embeds a user question using the shared `embedding_service` and fetches the `top_k` closest chunks from ChromaDB.
2. **Why do we need it?** Connects user questions to the exact matching PDF passages and metadata needed before sending context to an LLM.
3. **How does it work internally?** Calls `embedding_service.embed_query(question)` -> `vector_store_service.query_similar(...)` -> returns ranked `SourceChunk` results with `document_id`, `document`, `page`, `chunk_id`, `relevance_score`, and `content`.
4. **Input:** `question` string and `top_k` integer.
5. **Output:** `RetrievalResponse` with verified sources and cosine similarity scores.
6. **Used by:** `POST /chat/retrieve` (and the upcoming Ollama `/chat` endpoint).
7. **If removed:** There is no way to find relevant passages for a question.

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
