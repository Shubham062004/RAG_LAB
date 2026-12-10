"""Request and response schemas for retrieval and chat endpoints."""

from pydantic import BaseModel, Field

from app.core.config import settings


class RetrievalRequest(BaseModel):
    """Request body for testing semantic retrieval against indexed documents."""

    question: str = Field(..., min_length=1, description="User question to embed and search.")
    top_k: int = Field(
        default=settings.DEFAULT_TOP_K,
        ge=1,
        le=20,
        description="Number of most relevant chunks to retrieve.",
    )


class SourceChunk(BaseModel):
    """A retrieved document chunk with source metadata and similarity score."""

    document_id: str
    document: str
    page: int
    extraction_method: str = "native"
    chunk_id: str
    relevance_score: float
    content: str


class RetrievalResponse(BaseModel):
    """Response returned by manual similarity retrieval."""

    question: str
    embedding_model: str
    top_k: int
    results: list[SourceChunk]
