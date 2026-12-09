"""FastAPI application entry point for RAGLab."""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel

from app.core.config import settings


class HealthResponse(BaseModel):
    """Response model for the health check endpoint."""

    status: str
    app_name: str
    version: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Prepare required local storage directories before serving requests."""
    settings.resolve_dir(settings.DOCUMENTS_DIR).mkdir(parents=True, exist_ok=True)
    settings.resolve_dir(settings.CHROMA_DB_DIR).mkdir(parents=True, exist_ok=True)
    yield


app = FastAPI(
    title="RAGLab — From Basic RAG to Advanced Retrieval Systems",
    description=(
        "A from-scratch educational RAG application built with Python and FastAPI "
        "without high-level orchestration frameworks."
    ),
    version=settings.APP_VERSION,
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse, tags=["Health"])
def health_check() -> HealthResponse:
    """Verify that the API server is running and responsive."""
    return HealthResponse(
        status="ok",
        app_name=settings.APP_NAME,
        version=settings.APP_VERSION,
    )
