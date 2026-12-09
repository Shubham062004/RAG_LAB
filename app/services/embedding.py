"""Sentence Transformers embedding service with batched document encoding."""

from collections.abc import Callable
import logging
import threading
from typing import TYPE_CHECKING

from app.core.config import settings

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)


class EmbeddingService:
    """Wraps a single SentenceTransformer model for both document chunks and queries.

    Using one shared service guarantees that documents and user questions are always
    projected into the exact same vector space.
    """

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self._model: "SentenceTransformer | None" = None
        self._load_lock = threading.Lock()

    def _get_model(self) -> "SentenceTransformer":
        """Lazily import and load the embedding model once in a thread-safe manner."""
        if self._model is None:
            with self._load_lock:
                if self._model is None:
                    logger.info("Loading embedding model '%s'...", self.model_name)
                    from sentence_transformers import SentenceTransformer

                    self._model = SentenceTransformer(self.model_name)
                    logger.info(
                        "Loaded embedding model '%s' (dim=%s)",
                        self.model_name,
                        self._model.get_sentence_embedding_dimension(),
                    )
        return self._model

    @property
    def dimension(self) -> int | None:
        """Return vector dimension once the model is loaded (384 for all-MiniLM-L6-v2)."""
        model = self._get_model()
        return model.get_sentence_embedding_dimension()

    def embed_documents(
        self,
        texts: list[str],
        batch_size: int | None = None,
        on_batch_complete: Callable[[int, int], None] | None = None,
    ) -> list[list[float]]:
        """Generate normalized embeddings in fixed-size batches to control RAM usage."""
        if not texts:
            return []

        effective_batch_size = batch_size or settings.EMBEDDING_BATCH_SIZE
        if effective_batch_size <= 0:
            raise ValueError("batch_size must be positive.")

        model = self._get_model()
        total = len(texts)
        all_embeddings: list[list[float]] = []

        for start in range(0, total, effective_batch_size):
            batch = texts[start : start + effective_batch_size]
            vectors = model.encode(
                batch,
                batch_size=len(batch),
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            all_embeddings.extend(vectors.tolist())

            processed = min(start + len(batch), total)
            logger.info(
                "Embedded batch %d-%d of %d chunks using '%s'",
                start + 1,
                processed,
                total,
                self.model_name,
            )
            if on_batch_complete:
                on_batch_complete(processed, total)

        return all_embeddings

    def embed_query(self, query: str) -> list[float]:
        """Embed a single user question using the exact same model and normalization."""
        cleaned = query.strip()
        if not cleaned:
            raise ValueError("Query text must not be empty.")

        model = self._get_model()
        vector = model.encode(
            [cleaned],
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0]
        return vector.tolist()


# Shared singleton used by both document indexing and query retrieval.
embedding_service = EmbeddingService(model_name=settings.EMBEDDING_MODEL_NAME)
