"""Manual similarity search and retrieval service."""

import logging

from app.services.embedding import embedding_service
from app.services.vector_store import vector_store_service

logger = logging.getLogger(__name__)


def retrieve_relevant_chunks(question: str, top_k: int = 3) -> dict:
    """Embed a user question with the shared model and query ChromaDB for top_k matches."""
    query_embedding = embedding_service.embed_query(question)
    matches = vector_store_service.query_similar(
        query_embedding=query_embedding,
        top_k=top_k,
    )
    logger.info(
        "Retrieved %d chunk(s) using '%s' for query length=%d",
        len(matches),
        embedding_service.model_name,
        len(question),
    )
    return {
        "question": question.strip(),
        "embedding_model": embedding_service.model_name,
        "top_k": top_k,
        "results": matches,
    }
