"""Application configuration loaded from environment variables and .env."""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# Resolve the repository root (RAG_LAB/) regardless of current working directory.
BASE_DIR = Path(__file__).resolve().parent.parent.parent


class Settings(BaseSettings):
    """Central settings for RAGLab.

    Values can be overridden via environment variables or a local `.env` file.
    Keeping configuration here keeps business logic free of hardcoded paths or keys.
    """

    APP_NAME: str = "RAGLab"
    APP_VERSION: str = "0.1.0"
    DEBUG: bool = True

    DOCUMENTS_DIR: Path = BASE_DIR / "documents"
    CHROMA_DB_DIR: Path = BASE_DIR / "chroma_db"

    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    def resolve_dir(self, path: Path) -> Path:
        """Resolve a directory path relative to the project root if it is not absolute."""
        return path if path.is_absolute() else (BASE_DIR / path).resolve()


settings = Settings()
