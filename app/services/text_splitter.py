"""Manual text chunking service with configurable size, overlap, and rich metadata."""

from dataclasses import dataclass
import logging

from app.services.document_loader import PDFExtractionResult

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class DocumentChunk:
    """A single chunk of extracted text paired with Chroma-compatible metadata."""

    chunk_id: str
    text: str
    metadata: dict[str, str | int]


def split_text_with_overlap(
    text: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[str]:
    """Split a string into overlapping chunks without losing text between boundaries.

    Prefers breaking at natural boundaries (paragraph, newline, sentence, or space)
    in the second half of each window so words are rarely cut mid-token.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and strictly less than chunk_size.")

    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    text_len = len(cleaned)
    start = 0
    min_split_offset = chunk_size // 2

    while start < text_len:
        end = min(start + chunk_size, text_len)

        if end < text_len:
            # Prefer clean boundaries near the end of the window without shrinking too much.
            split_at = -1
            for separator in ("\n\n", "\n", ". ", " "):
                pos = cleaned.rfind(separator, start + min_split_offset, end)
                if pos != -1:
                    split_at = pos + len(separator)
                    break
            if split_at > start:
                end = split_at

        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= text_len:
            break

        next_start = end - chunk_overlap
        if next_start <= start:
            # Guarantee forward progress even on unbroken strings.
            next_start = start + 1
        start = next_start

    return chunks


def chunk_extracted_pages(
    extraction: PDFExtractionResult,
    file_hash: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[DocumentChunk]:
    """Convert extracted PDF pages into overlapping chunks with full source metadata."""
    chunks: list[DocumentChunk] = []
    global_chunk_index = 0

    for page in extraction.pages:
        page_chunks = split_text_with_overlap(
            page.text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        for piece in page_chunks:
            chunk_id = f"{extraction.document_id}_p{page.page_number}_c{global_chunk_index}"
            chunks.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    text=piece,
                    metadata={
                        "document_id": extraction.document_id,
                        "filename": extraction.filename,
                        "file_hash": file_hash,
                        "page": page.page_number,
                        "page_number": page.page_number,
                        "extraction_method": page.extraction_method,
                        "chunk_id": chunk_id,
                        "chunk_index": global_chunk_index,
                    },
                )
            )
            global_chunk_index += 1

    logger.info(
        "Created %d chunks for document_id=%s (%s) with chunk_size=%d, overlap=%d",
        len(chunks),
        extraction.document_id,
        extraction.filename,
        chunk_size,
        chunk_overlap,
    )
    return chunks
