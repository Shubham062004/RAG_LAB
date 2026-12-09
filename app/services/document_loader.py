"""PDF document loading and text extraction service using PyMuPDF."""

from collections.abc import Callable
from dataclasses import dataclass, field
import logging
from pathlib import Path
import re

import pymupdf

logger = logging.getLogger(__name__)


class PDFExtractionError(Exception):
    """Raised when a PDF cannot be opened, is encrypted, or is structurally invalid."""


class ScannedPDFError(PDFExtractionError):
    """Raised when a PDF contains no extractable text and requires OCR."""

    def __init__(self, filename: str, total_pages: int, image_only_pages: int) -> None:
        self.filename = filename
        self.total_pages = total_pages
        self.image_only_pages = image_only_pages
        super().__init__(
            f"PDF '{filename}' appears to be a scanned or image-only document "
            f"(0 of {total_pages} pages contained extractable text; "
            f"{image_only_pages} page(s) contain embedded images). "
            "OCR is required before this document can be indexed."
        )


@dataclass(slots=True)
class ExtractedPage:
    """Extracted text for a single PDF page (1-based page number)."""

    page_number: int
    text: str
    char_count: int


@dataclass(slots=True)
class PDFExtractionResult:
    """Full text extraction summary for an uploaded PDF."""

    document_id: str
    filename: str
    total_pages: int
    pages: list[ExtractedPage]
    empty_page_numbers: list[int] = field(default_factory=list)
    image_only_pages: int = 0
    total_characters: int = 0
    warnings: list[str] = field(default_factory=list)


def _normalize_page_text(raw_text: str) -> str:
    """Clean excessive whitespace while preserving readable line and paragraph structure."""
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_text_from_pdf(
    pdf_path: Path,
    document_id: str,
    filename: str,
    min_page_text_chars: int = 20,
    on_progress: Callable[[int, int], None] | None = None,
) -> PDFExtractionResult:
    """Extract text page by page from a PDF while detecting scanned/empty pages.

    Processes pages sequentially to keep memory usage low on large (100-200 MB) PDFs.
    """
    if not pdf_path.exists():
        raise PDFExtractionError(f"PDF file not found on disk: {pdf_path}")

    pages: list[ExtractedPage] = []
    empty_page_numbers: list[int] = []
    image_only_pages = 0
    total_characters = 0
    warnings: list[str] = []

    try:
        with pymupdf.open(pdf_path) as doc:
            if doc.needs_pass:
                raise PDFExtractionError(
                    f"PDF '{filename}' is password-protected or encrypted. "
                    "Please remove password protection and upload again."
                )

            total_pages = doc.page_count
            if total_pages == 0:
                raise PDFExtractionError(f"PDF '{filename}' contains 0 pages.")

            logger.info(
                "Starting PDF extraction for document_id=%s (%s, %d pages)",
                document_id,
                filename,
                total_pages,
            )

            for page_idx in range(total_pages):
                page_number = page_idx + 1
                page = doc.load_page(page_idx)
                cleaned_text = _normalize_page_text(page.get_text("text") or "")

                if len(cleaned_text) < min_page_text_chars:
                    empty_page_numbers.append(page_number)
                    if len(page.get_images(full=False)) > 0:
                        image_only_pages += 1
                else:
                    char_count = len(cleaned_text)
                    total_characters += char_count
                    pages.append(
                        ExtractedPage(
                            page_number=page_number,
                            text=cleaned_text,
                            char_count=char_count,
                        )
                    )

                if on_progress and (page_number % 25 == 0 or page_number == total_pages):
                    on_progress(page_number, total_pages)

    except PDFExtractionError:
        raise
    except Exception as exc:
        raise PDFExtractionError(
            f"Failed to read PDF '{filename}'. The file may be corrupted or invalid: {exc}"
        ) from exc

    if not pages:
        raise ScannedPDFError(
            filename=filename,
            total_pages=total_pages,
            image_only_pages=image_only_pages,
        )

    if empty_page_numbers:
        sample_pages = ", ".join(str(p) for p in empty_page_numbers[:10])
        suffix = "..." if len(empty_page_numbers) > 10 else ""
        warning_msg = (
            f"{len(empty_page_numbers)} of {total_pages} page(s) contained little or no "
            f"extractable text (pages: {sample_pages}{suffix}) and were skipped. "
            "If those pages contain scanned text, OCR is required for them."
        )
        warnings.append(warning_msg)
        logger.warning("document_id=%s: %s", document_id, warning_msg)

    logger.info(
        "Completed PDF extraction for document_id=%s: %d/%d pages extracted, %d chars",
        document_id,
        len(pages),
        total_pages,
        total_characters,
    )

    return PDFExtractionResult(
        document_id=document_id,
        filename=filename,
        total_pages=total_pages,
        pages=pages,
        empty_page_numbers=empty_page_numbers,
        image_only_pages=image_only_pages,
        total_characters=total_characters,
        warnings=warnings,
    )
