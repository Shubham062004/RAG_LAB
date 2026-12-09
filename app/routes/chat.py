"""Retrieval test route using the shared embedding model and ChromaDB."""

import logging

from fastapi import APIRouter, HTTPException, status

from app.schemas.chat import RetrievalRequest, RetrievalResponse, SourceChunk
from app.services.retrieval import retrieve_relevant_chunks

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/chat", tags=["Chat & Retrieval"])


@router.post(
    "/retrieve",
    response_model=RetrievalResponse,
    summary="Embed a question and retrieve the top-k matching chunks from ChromaDB",
)
def retrieve_chunks(payload: RetrievalRequest) -> RetrievalResponse:
    """Test query embedding and semantic similarity search without requiring an LLM yet."""
    try:
        result = retrieve_relevant_chunks(
            question=payload.question,
            top_k=payload.top_k,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        logger.exception("Retrieval failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Retrieval failed: {exc}",
        ) from exc

    return RetrievalResponse(
        question=result["question"],
        embedding_model=result["embedding_model"],
        top_k=result["top_k"],
        results=[SourceChunk(**item) for item in result["results"]],
    )
