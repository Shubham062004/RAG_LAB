"""FastAPI application entry point for RAGLab."""

from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI
from fastapi.responses import RedirectResponse
from pydantic import BaseModel

from app.core.config import settings
from app.routes.chat import router as chat_router
from app.routes.document import router as document_router
from app.services.vector_store import vector_store_service

logging.basicConfig(
    level=logging.INFO if settings.DEBUG else logging.WARNING,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)


class HealthResponse(BaseModel):
    """Response model for the health check endpoint."""

    status: str
    app_name: str
    version: str
    embedding_model: str
    chroma_persist_dir: str
    indexed_vectors: int


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize local directories and persistent ChromaDB storage before serving."""
    settings.resolve_dir(settings.DOCUMENTS_DIR).mkdir(parents=True, exist_ok=True)
    settings.resolve_dir(settings.CHROMA_DB_DIR).mkdir(parents=True, exist_ok=True)
    vector_store_service.initialize()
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

app.include_router(document_router)
app.include_router(chat_router)


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    """Redirect the bare base URL straight to Swagger UI."""
    return RedirectResponse(url="/docs")


@app.get("/health", response_model=HealthResponse, tags=["Health"])
def health_check() -> HealthResponse:
    """Verify that the API server and persistent vector store are ready."""
    return HealthResponse(
        status="ok",
        app_name=settings.APP_NAME,
        version=settings.APP_VERSION,
        embedding_model=settings.EMBEDDING_MODEL_NAME,
        chroma_persist_dir=str(vector_store_service.persist_dir),
        indexed_vectors=vector_store_service.total_vectors(),
    )
