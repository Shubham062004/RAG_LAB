"""ChromaDB PersistentClient vector storage and persistent document manifest."""

from collections.abc import Callable
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import threading

import chromadb
from chromadb.config import Settings as ChromaSettings

from app.core.config import settings
from app.services.text_splitter import DocumentChunk

logger = logging.getLogger(__name__)


def _utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).isoformat()


@dataclass(slots=True)
class DocumentRecord:
    """Persistent record tracking uploaded document metadata and indexing progress."""

    document_id: str
    filename: str
    file_hash: str
    file_size_bytes: int
    file_size_mb: float
    stored_path: str
    status: str
    progress_percent: int
    progress_message: str
    embedding_model: str
    created_at: str
    updated_at: str
    total_pages: int = 0
    processed_pages: int = 0
    extracted_pages: int = 0
    native_text_pages: int = 0
    ocr_pages: int = 0
    failed_pages: int = 0
    empty_pages: int = 0
    total_extracted_characters: int = 0
    total_chunks: int = 0
    embedded_chunks: int = 0
    total_embeddings: int = 0
    indexing_status: str = ""
    partial_indexing: bool = False
    page_limit_applied: int | None = None
    warnings: list[str] = field(default_factory=list)
    error_message: str | None = None


class VectorStoreService:
    """Manages persistent ChromaDB storage and document lifecycle metadata."""

    def __init__(self, persist_dir: Path | None = None, collection_name: str | None = None) -> None:
        self.persist_dir = persist_dir or settings.resolve_dir(settings.CHROMA_DB_DIR)
        self.collection_name = collection_name or settings.CHROMA_COLLECTION_NAME
        self.manifest_path = self.persist_dir / "documents_manifest.json"
        self._manifest_lock = threading.Lock()
        self._client = None
        self._collection = None
        self._records: dict[str, DocumentRecord] = {}

    def initialize(self) -> None:
        """Initialize PersistentClient, load collection, and restore document manifest."""
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        if self._client is None:
            logger.info("Initializing ChromaDB PersistentClient at '%s'", self.persist_dir)
            self._client = chromadb.PersistentClient(
                path=str(self.persist_dir),
                settings=ChromaSettings(anonymized_telemetry=False),
            )
            self._collection = self._client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
            self._load_manifest()
            self._reconcile_interrupted_jobs()
            logger.info(
                "ChromaDB collection '%s' ready (%d vector(s), %d document record(s))",
                self.collection_name,
                self._collection.count(),
                len(self._records),
            )

    def _ensure_initialized(self):
        if self._collection is None:
            self.initialize()
        return self._collection

    def _load_manifest(self) -> None:
        allowed_fields = {f.name for f in fields(DocumentRecord)}
        with self._manifest_lock:
            if not self.manifest_path.exists():
                self._records = {}
                return
            try:
                raw = json.loads(self.manifest_path.read_text(encoding="utf-8"))
                loaded: dict[str, DocumentRecord] = {}
                for doc_id, entry in raw.items():
                    filtered = {k: v for k, v in entry.items() if k in allowed_fields}
                    rec = DocumentRecord(**filtered)
                    if not rec.indexing_status:
                        rec.indexing_status = rec.status
                    if rec.total_embeddings == 0 and rec.embedded_chunks > 0:
                        rec.total_embeddings = rec.embedded_chunks
                    loaded[doc_id] = rec
                self._records = loaded
            except Exception as exc:
                raise RuntimeError(
                    f"Failed to load document manifest at '{self.manifest_path}': {exc}"
                ) from exc

    def _save_manifest_locked(self) -> None:
        payload = {doc_id: asdict(record) for doc_id, record in self._records.items()}
        temp_path = self.manifest_path.with_suffix(".json.tmp")
        temp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(temp_path, self.manifest_path)

    def _reconcile_interrupted_jobs(self) -> None:
        """Mark any incomplete jobs left behind by an abrupt server stop as failed."""
        active_states = {"uploading", "extracting", "chunking", "embedding", "storing"}
        interrupted_ids: list[str] = []
        with self._manifest_lock:
            for record in self._records.values():
                if record.status in active_states:
                    record.status = "failed"
                    record.indexing_status = "failed"
                    record.progress_message = "Interrupted before completion"
                    record.error_message = (
                        "Indexing was interrupted by a server restart before completion. "
                        "Retry uploading this document or delete the failed entry."
                    )
                    record.updated_at = _utc_now_iso()
                    interrupted_ids.append(record.document_id)
            if interrupted_ids:
                self._save_manifest_locked()

        for doc_id in interrupted_ids:
            self.cleanup_vectors_for_document(doc_id)

    def create_or_retry_record(
        self,
        document_id: str,
        filename: str,
        file_hash: str,
        file_size_bytes: int,
        stored_path: Path,
        embedding_model: str,
    ) -> DocumentRecord:
        """Create a new record, or reset a previously failed record for the same file_hash.

        Reusing a failed record's document_id avoids duplicate manifest entries and cleans up
        any partial vectors from the failed attempt without touching unrelated documents.
        """
        self._ensure_initialized()
        now = _utc_now_iso()

        existing_failed_id: str | None = None
        with self._manifest_lock:
            for rec in self._records.values():
                if rec.file_hash == file_hash and rec.status == "failed":
                    existing_failed_id = rec.document_id
                    break

        if existing_failed_id is not None:
            self.cleanup_vectors_for_document(existing_failed_id)
            effective_doc_id = existing_failed_id
            logger.info(
                "Retrying previously failed upload using existing document_id=%s (%s)",
                effective_doc_id,
                filename,
            )
        else:
            effective_doc_id = document_id

        record = DocumentRecord(
            document_id=effective_doc_id,
            filename=filename,
            file_hash=file_hash,
            file_size_bytes=file_size_bytes,
            file_size_mb=round(file_size_bytes / (1024 * 1024), 2),
            stored_path=str(stored_path),
            status="extracting",
            indexing_status="extracting",
            progress_percent=5,
            progress_message="PDF uploaded; starting hybrid text/OCR extraction",
            embedding_model=embedding_model,
            created_at=now,
            updated_at=now,
        )
        with self._manifest_lock:
            self._records[effective_doc_id] = record
            self._save_manifest_locked()
        return DocumentRecord(**asdict(record))

    def update_record(self, document_id: str, **updates) -> DocumentRecord | None:
        """Update fields on an existing document record and flush to disk."""
        with self._manifest_lock:
            record = self._records.get(document_id)
            if record is None:
                return None
            for key, value in updates.items():
                setattr(record, key, value)
            if "status" in updates and "indexing_status" not in updates:
                record.indexing_status = str(updates["status"])
            if "embedded_chunks" in updates and "total_embeddings" not in updates:
                record.total_embeddings = int(updates["embedded_chunks"])
            record.updated_at = _utc_now_iso()
            self._save_manifest_locked()
            return DocumentRecord(**asdict(record))

    def get_record(self, document_id: str) -> DocumentRecord | None:
        """Return a copy of a single document record if it exists."""
        self._ensure_initialized()
        with self._manifest_lock:
            record = self._records.get(document_id)
            return DocumentRecord(**asdict(record)) if record else None

    def list_records(self) -> list[DocumentRecord]:
        """Return all tracked document records sorted newest first."""
        self._ensure_initialized()
        with self._manifest_lock:
            records = [DocumentRecord(**asdict(r)) for r in self._records.values()]
        return sorted(records, key=lambda r: r.created_at, reverse=True)

    def find_duplicate_by_hash(self, file_hash: str) -> DocumentRecord | None:
        """Check whether identical PDF content is already indexed or actively indexing."""
        collection = self._ensure_initialized()
        active_or_done = {"uploading", "extracting", "chunking", "embedding", "storing", "completed"}
        with self._manifest_lock:
            for record in self._records.values():
                if record.file_hash == file_hash and record.status in active_or_done:
                    return DocumentRecord(**asdict(record))

        # Secondary check directly against ChromaDB in case manifest was cleared externally.
        existing = collection.get(where={"file_hash": file_hash}, limit=1, include=["metadatas"])
        if existing and existing.get("ids"):
            meta = (existing.get("metadatas") or [{}])[0] or {}
            now = _utc_now_iso()
            return DocumentRecord(
                document_id=str(meta.get("document_id", "unknown")),
                filename=str(meta.get("filename", "unknown")),
                file_hash=file_hash,
                file_size_bytes=0,
                file_size_mb=0.0,
                stored_path="",
                status="completed",
                indexing_status="completed",
                progress_percent=100,
                progress_message="Already indexed in ChromaDB",
                embedding_model=settings.EMBEDDING_MODEL_NAME,
                created_at=now,
                updated_at=now,
            )
        return None

    def add_chunks(
        self,
        chunks: list[DocumentChunk],
        embeddings: list[list[float]],
        batch_size: int | None = None,
        on_batch_complete: Callable[[int, int], None] | None = None,
    ) -> int:
        """Store chunks, embeddings, and metadata in ChromaDB using safe batch sizes."""
        if len(chunks) != len(embeddings):
            raise ValueError("Number of chunks must match number of embeddings.")
        if not chunks:
            return 0

        collection = self._ensure_initialized()
        effective_batch_size = batch_size or settings.CHROMA_UPSERT_BATCH_SIZE
        total = len(chunks)

        for start in range(0, total, effective_batch_size):
            end = min(start + effective_batch_size, total)
            batch_chunks = chunks[start:end]
            batch_embeddings = embeddings[start:end]

            collection.add(
                ids=[chunk.chunk_id for chunk in batch_chunks],
                documents=[chunk.text for chunk in batch_chunks],
                embeddings=batch_embeddings,
                metadatas=[chunk.metadata for chunk in batch_chunks],
            )
            logger.info("Stored vector batch %d-%d of %d in ChromaDB", start + 1, end, total)
            if on_batch_complete:
                on_batch_complete(end, total)

        return total

    def delete_document(self, document_id: str) -> tuple[bool, int, str | None, bool]:
        """Delete a document's vectors from ChromaDB, its local PDF file, and manifest entry."""
        collection = self._ensure_initialized()

        with self._manifest_lock:
            record = self._records.get(document_id)

        existing = collection.get(where={"document_id": document_id}, include=[])
        vector_ids = existing.get("ids") or []
        deleted_chunks = len(vector_ids)

        if record is None and deleted_chunks == 0:
            return False, 0, None, False

        if deleted_chunks > 0:
            collection.delete(where={"document_id": document_id})
            logger.info(
                "Deleted %d vector(s) from ChromaDB for document_id=%s",
                deleted_chunks,
                document_id,
            )

        filename = record.filename if record else None
        file_deleted = False
        if record and record.stored_path:
            pdf_path = Path(record.stored_path)
            if pdf_path.exists():
                pdf_path.unlink(missing_ok=True)
                file_deleted = True
                logger.info("Removed local PDF file '%s'", pdf_path)

        with self._manifest_lock:
            if document_id in self._records:
                del self._records[document_id]
                self._save_manifest_locked()

        return True, deleted_chunks, filename, file_deleted

    def remove_record_only(self, document_id: str) -> None:
        """Remove a manifest entry (used when pre-index validation rejects a file)."""
        with self._manifest_lock:
            if document_id in self._records:
                del self._records[document_id]
                self._save_manifest_locked()

    def cleanup_vectors_for_document(self, document_id: str) -> int:
        """Delete any partial vectors for a failed upload without touching manifest history."""
        collection = self._ensure_initialized()
        existing = collection.get(where={"document_id": document_id}, include=[])
        vector_ids = existing.get("ids") or []
        if vector_ids:
            collection.delete(where={"document_id": document_id})
            logger.info(
                "Cleaned up %d partial vector(s) for document_id=%s",
                len(vector_ids),
                document_id,
            )
        return len(vector_ids)

    def total_vectors(self) -> int:
        """Return total number of stored chunk vectors in the collection."""
        collection = self._ensure_initialized()
        return collection.count()

    def query_similar(self, query_embedding: list[float], top_k: int = 3) -> list[dict]:
        """Search ChromaDB for the top_k most semantically similar chunks."""
        collection = self._ensure_initialized()
        count = collection.count()
        if count == 0:
            return []

        n_results = min(top_k, count)
        raw = collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )

        documents = (raw.get("documents") or [[]])[0]
        metadatas = (raw.get("metadatas") or [[]])[0]
        distances = (raw.get("distances") or [[]])[0]
        ids = (raw.get("ids") or [[]])[0]

        results: list[dict] = []
        for idx, doc_text in enumerate(documents):
            meta = metadatas[idx] if idx < len(metadatas) and metadatas[idx] else {}
            distance = float(distances[idx]) if idx < len(distances) else 1.0
            relevance_score = round(max(0.0, min(1.0, 1.0 - distance)), 4)
            results.append(
                {
                    "document_id": str(meta.get("document_id", "")),
                    "document": str(meta.get("filename", "")),
                    "page": int(meta.get("page_number", meta.get("page", 0))),
                    "extraction_method": str(meta.get("extraction_method", "native")),
                    "chunk_id": str(meta.get("chunk_id", ids[idx] if idx < len(ids) else "")),
                    "relevance_score": relevance_score,
                    "content": doc_text,
                }
            )
        return results


vector_store_service = VectorStoreService()
