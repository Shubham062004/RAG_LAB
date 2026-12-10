"""Application configuration loaded from environment variables and .env."""

from pathlib import Path

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Resolve the repository root (RAG_LAB/) regardless of current working directory.
BASE_DIR = Path(__file__).resolve().parent.parent.parent


class Settings(BaseSettings):
    """Central settings for RAGLab.

    Values can be overridden via environment variables or a local `.env` file.
    Keeping configuration here keeps business logic free of hardcoded paths or limits.
    """

    APP_NAME: str = "RAGLab"
    APP_VERSION: str = "0.1.0"
    DEBUG: bool = True

    DOCUMENTS_DIR: Path = BASE_DIR / "documents"
    CHROMA_DB_DIR: Path = BASE_DIR / "chroma_db"

    # Upload & streaming settings
    MAX_UPLOAD_SIZE_MB: int = Field(default=250, ge=1)
    UPLOAD_STREAM_CHUNK_BYTES: int = Field(default=1024 * 1024, ge=4096)

    # PDF extraction & chunking settings
    MIN_PAGE_TEXT_CHARS: int = Field(default=20, ge=1)
    MAX_PAGES_TO_PROCESS: int = Field(
        default=3,
        ge=0,
        description="Maximum pages to process per PDF (0 = process all pages).",
    )
    CHUNK_SIZE: int = Field(default=1000, ge=100)
    CHUNK_OVERLAP: int = Field(default=200, ge=0)

    # OCR fallback settings (Tesseract)
    TESSERACT_CMD: str = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    OCR_LANGUAGE: str = "eng"
    OCR_DPI: int = Field(default=200, ge=72, le=600)

    # Embedding settings (shared between document indexing and query retrieval)
    EMBEDDING_MODEL_NAME: str = "all-MiniLM-L6-v2"
    EMBEDDING_BATCH_SIZE: int = Field(default=64, ge=1, le=512)

    # ChromaDB settings
    CHROMA_COLLECTION_NAME: str = "raglab_documents"
    CHROMA_UPSERT_BATCH_SIZE: int = Field(default=500, ge=1, le=5000)

    # Retrieval defaults
    DEFAULT_TOP_K: int = Field(default=3, ge=1, le=20)

    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @model_validator(mode="after")
    def validate_chunk_settings(self) -> "Settings":
        """Ensure chunk overlap is strictly smaller than chunk size."""
        if self.CHUNK_OVERLAP >= self.CHUNK_SIZE:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE.")
        return self

    @property
    def max_upload_size_bytes(self) -> int:
        """Return the configured maximum upload size in bytes."""
        return self.MAX_UPLOAD_SIZE_MB * 1024 * 1024

    def resolve_dir(self, path: Path) -> Path:
        """Resolve a directory path relative to the project root if it is not absolute."""
        return path if path.is_absolute() else (BASE_DIR / path).resolve()


settings = Settings()
