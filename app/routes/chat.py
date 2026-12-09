"""Chat and RAG query routes (to be implemented in the Retrieval / Ollama stages)."""

from fastapi import APIRouter

router = APIRouter(prefix="/chat", tags=["Chat"])
