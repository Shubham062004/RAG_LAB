"""Document upload, listing, progress status, and deletion routes."""

from dataclasses import asdict
import hashlib
import logging
from pathlib import Path
import time
import uuid

from fastapi import APIRouter, File, HTTPException, UploadFile, status
from starlette.concurrency import run_in_threadpool

from app.core.config import settings
from app.schemas.document import (
    DocumentDeleteResponse,
    DocumentListResponse,
    DocumentStatusResponse,
    DocumentUploadResponse,
)
from app.services.document_loader import (
    PDFExtractionError,
    ScannedPDFError,
    extract_text_from_pdf,
)
from app.services.embedding import embedding_service
from app.services.text_splitter import chunk_extracted_pages
from app.services.vector_store import DocumentRecord, vector_store_service

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/documents", tags=["Documents"])


def _record_to_schema(record: DocumentRecord) -> DocumentStatusResponse:
    """Convert internal DocumentRecord dataclass into a Pydantic response model."""
    data = asdict(record)
    data.pop("stored_path", None)
    return DocumentStatusResponse(**data)


def _index_saved_pdf(
    document_id: str,
    filename: str,
    file_hash: str,
    pdf_path: Path,
) -> DocumentRecord:
    """Run CPU-bound extraction, chunking, batch embedding, and ChromaDB persistence."""
    try:
        def on_extract_progress(page_num: int, total_pages: int) -> None:
            pct = 5 + int(30 * (page_num / total_pages))
            vector_store_service.update_record(
                document_id,
                status="extracting",
                progress_percent=pct,
                progress_message=f"Extracted {page_num}/{total_pages} pages",
                total_pages=total_pages,
                extracted_pages=page_num,
            )

        extraction = extract_text_from_pdf(
            pdf_path=pdf_path,
            document_id=document_id,
            filename=filename,
            min_page_text_chars=settings.MIN_PAGE_TEXT_CHARS,
            on_progress=on_extract_progress,
        )

        vector_store_service.update_record(
            document_id,
            status="chunking",
            progress_percent=40,
            progress_message=f"Splitting {len(extraction.pages)} extracted pages into chunks",
            total_pages=extraction.total_pages,
            extracted_pages=len(extraction.pages),
            empty_pages=len(extraction.empty_page_numbers),
            warnings=extraction.warnings,
        )

        chunks = chunk_extracted_pages(
            extraction=extraction,
            file_hash=file_hash,
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP,
        )
        if not chunks:
            raise PDFExtractionError(
                f"No text chunks could be created from '{filename}'."
            )

        total_chunks = len(chunks)
        vector_store_service.update_record(
            document_id,
            status="embedding",
            progress_percent=45,
            progress_message=f"Generating embeddings in batches for {total_chunks} chunks",
            total_chunks=total_chunks,
        )

        def on_embed_progress(done: int, total: int) -> None:
            pct = 45 + int(40 * (done / total))
            vector_store_service.update_record(
                document_id,
                status="embedding",
                progress_percent=pct,
                progress_message=f"Embedded {done}/{total} chunks ({embedding_service.model_name})",
                embedded_chunks=done,
            )

        embeddings = embedding_service.embed_documents(
            texts=[chunk.text for chunk in chunks],
            batch_size=settings.EMBEDDING_BATCH_SIZE,
            on_batch_complete=on_embed_progress,
        )

        vector_store_service.update_record(
            document_id,
            status="storing",
            progress_percent=85,
            progress_message=f"Storing {total_chunks} vectors in ChromaDB",
        )

        def on_store_progress(done: int, total: int) -> None:
            pct = 85 + int(14 * (done / total))
            vector_store_service.update_record(
                document_id,
                status="storing",
                progress_percent=pct,
                progress_message=f"Stored {done}/{total} vectors in ChromaDB",
            )

        vector_store_service.add_chunks(
            chunks=chunks,
            embeddings=embeddings,
            batch_size=settings.CHROMA_UPSERT_BATCH_SIZE,
            on_batch_complete=on_store_progress,
        )

        updated = vector_store_service.update_record(
            document_id,
            status="completed",
            progress_percent=100,
            progress_message=f"Indexed {total_chunks} chunks from {len(extraction.pages)} pages",
            embedded_chunks=total_chunks,
        )
        assert updated is not None
        return updated

    except (ScannedPDFError, PDFExtractionError):
        # Remove rejected file and manifest record so user can fix/OCR and retry cleanly.
        pdf_path.unlink(missing_ok=True)
        vector_store_service.remove_record_only(document_id)
        raise
    except Exception as exc:
        logger.exception("Unexpected error indexing document_id=%s (%s)", document_id, filename)
        vector_store_service.cleanup_vectors_for_document(document_id)
        pdf_path.unlink(missing_ok=True)
        vector_store_service.update_record(
            document_id,
            status="failed",
            progress_message="Indexing failed",
            error_message=str(exc),
        )
        raise


@router.post(
    "/upload",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload and index a PDF document",
)
async def upload_document(file: UploadFile = File(...)) -> DocumentUploadResponse:
    """Stream a PDF to disk, validate size/duplicates, extract text, chunk, embed, and store."""
    started_at = time.perf_counter()

    if not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is missing a filename.",
        )

    safe_filename = Path(file.filename).name
    if not safe_filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Only PDF files are supported. Received '{safe_filename}'.",
        )

    documents_dir = settings.resolve_dir(settings.DOCUMENTS_DIR)
    documents_dir.mkdir(parents=True, exist_ok=True)

    document_id = uuid.uuid4().hex[:12]
    temp_path = documents_dir / f".uploading_{document_id}_{safe_filename}"
    final_path = documents_dir / f"{document_id}_{safe_filename}"

    max_bytes = settings.max_upload_size_bytes
    stream_chunk_bytes = settings.UPLOAD_STREAM_CHUNK_BYTES
    hasher = hashlib.sha256()
    total_bytes = 0
    checked_header = False

    try:
        with temp_path.open("wb") as out_file:
            while True:
                chunk = await file.read(stream_chunk_bytes)
                if not chunk:
                    break

                if not checked_header:
                    checked_header = True
                    if not chunk.startswith(b"%PDF-"):
                        raise HTTPException(
                            status_code=status.HTTP_400_BAD_REQUEST,
                            detail=(
                                f"File '{safe_filename}' is not a valid PDF "
                                "(missing %PDF- signature)."
                            ),
                        )

                total_bytes += len(chunk)
                if total_bytes > max_bytes:
                    raise HTTPException(
                        status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                        detail=(
                            f"File '{safe_filename}' exceeds the maximum allowed upload size "
                            f"of {settings.MAX_UPLOAD_SIZE_MB} MB."
                        ),
                    )

                hasher.update(chunk)
                out_file.write(chunk)

        if total_bytes == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Uploaded file '{safe_filename}' is empty (0 bytes).",
            )

        file_hash = hasher.hexdigest()
        duplicate = vector_store_service.find_duplicate_by_hash(file_hash)
        if duplicate is not None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=(
                    f"Duplicate document detected: '{safe_filename}' has the same content "
                    f"as already indexed document '{duplicate.filename}' "
                    f"(document_id='{duplicate.document_id}', status='{duplicate.status}'). "
                    f"Delete '{duplicate.document_id}' first if you want to re-index it."
                ),
            )

        temp_path.replace(final_path)
    except HTTPException:
        temp_path.unlink(missing_ok=True)
        raise
    except Exception as exc:
        temp_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed while saving uploaded PDF '{safe_filename}': {exc}",
        ) from exc
    finally:
        await file.close()

    logger.info(
        "Streamed upload '%s' (%.2f MB, document_id=%s)",
        safe_filename,
        total_bytes / (1024 * 1024),
        document_id,
    )

    vector_store_service.create_record(
        document_id=document_id,
        filename=safe_filename,
        file_hash=file_hash,
        file_size_bytes=total_bytes,
        stored_path=final_path,
        embedding_model=embedding_service.model_name,
    )

    try:
        record = await run_in_threadpool(
            _index_saved_pdf,
            document_id,
            safe_filename,
            file_hash,
            final_path,
        )
    except ScannedPDFError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    except PDFExtractionError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Indexing failed for '{safe_filename}': {exc}",
        ) from exc

    elapsed = round(time.perf_counter() - started_at, 2)
    payload = asdict(record)
    payload.pop("stored_path", None)
    return DocumentUploadResponse(
        **payload,
        elapsed_seconds=elapsed,
        message=(
            f"Successfully indexed '{record.filename}' into {record.total_chunks} chunks "
            f"across {record.extracted_pages}/{record.total_pages} page(s) in {elapsed}s."
        ),
    )


@router.get(
    "",
    response_model=DocumentListResponse,
    summary="List uploaded and indexed documents",
)
def list_documents() -> DocumentListResponse:
    """List all tracked documents along with ChromaDB vector counts and persistence path."""
    records = vector_store_service.list_records()
    return DocumentListResponse(
        total_documents=len(records),
        total_vectors=vector_store_service.total_vectors(),
        embedding_model=embedding_service.model_name,
        chroma_persist_dir=str(vector_store_service.persist_dir),
        documents=[_record_to_schema(record) for record in records],
    )


@router.get(
    "/{document_id}",
    response_model=DocumentStatusResponse,
    summary="Get status and indexing progress for a single document",
)
def get_document_status(document_id: str) -> DocumentStatusResponse:
    """Return indexing progress, page/chunk counts, and any warnings or errors."""
    record = vector_store_service.get_record(document_id)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{document_id}' was not found.",
        )
    return _record_to_schema(record)


@router.delete(
    "/{document_id}",
    response_model=DocumentDeleteResponse,
    summary="Delete a document and all its ChromaDB vectors",
)
def delete_document(document_id: str) -> DocumentDeleteResponse:
    """Remove a document's vectors from ChromaDB, delete its PDF file, and clear manifest."""
    found, deleted_chunks, filename, file_deleted = vector_store_service.delete_document(document_id)
    if not found:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{document_id}' was not found.",
        )
    return DocumentDeleteResponse(
        document_id=document_id,
        filename=filename,
        deleted_chunks=deleted_chunks,
        file_deleted=file_deleted,
        message=(
            f"Deleted document '{filename or document_id}' and removed "
            f"{deleted_chunks} vector(s) from ChromaDB."
        ),
    )
