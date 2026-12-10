"""Pydantic schemas for document upload, indexing progress, listing, and deletion."""

from pydantic import BaseModel, Field


class DocumentStatusResponse(BaseModel):
    """Represents a stored document and its indexing status/statistics."""

    document_id: str
    filename: str
    file_hash: str
    file_size_bytes: int
    file_size_mb: float
    status: str
    indexing_status: str
    progress_percent: int = Field(ge=0, le=100)
    progress_message: str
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
    partial_indexing: bool = False
    page_limit_applied: int | None = None
    embedding_model: str
    warnings: list[str] = Field(default_factory=list)
    error_message: str | None = None
    created_at: str
    updated_at: str


class DocumentUploadResponse(DocumentStatusResponse):
    """Response returned after uploading and indexing a PDF document."""

    elapsed_seconds: float
    message: str


class DocumentListResponse(BaseModel):
    """Response returned by GET /documents."""

    total_documents: int
    total_vectors: int
    embedding_model: str
    chroma_persist_dir: str
    documents: list[DocumentStatusResponse]


class DocumentDeleteResponse(BaseModel):
    """Response returned after deleting a document and its associated vectors."""

    document_id: str
    filename: str | None = None
    deleted_chunks: int
    file_deleted: bool
    message: str
