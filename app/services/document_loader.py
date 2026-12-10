"""Hybrid PDF text extraction service (PyMuPDF native text + Tesseract OCR fallback)."""

from collections.abc import Callable
from dataclasses import dataclass, field
import logging
from pathlib import Path
import re

from PIL import Image
import pymupdf
import pytesseract

from app.core.config import settings

logger = logging.getLogger(__name__)


class PDFExtractionError(Exception):
    """Raised when a PDF cannot be opened, is encrypted, or yields no usable text."""


class ScannedPDFError(PDFExtractionError):
    """Raised when no usable text can be extracted even after OCR fallback."""

    def __init__(
        self,
        filename: str,
        total_pages: int,
        processed_pages: int,
        failed_pages: int,
    ) -> None:
        self.filename = filename
        self.total_pages = total_pages
        self.processed_pages = processed_pages
        self.failed_pages = failed_pages
        super().__init__(
            f"No readable text could be extracted from '{filename}' "
            f"(processed {processed_pages}/{total_pages} page(s); "
            f"failed_pages={failed_pages}). "
            "Check scan quality, OCR language, or page limit."
        )


@dataclass(slots=True)
class ExtractedPage:
    """Extracted text for a single PDF page (1-based page number)."""

    page_number: int
    text: str
    char_count: int
    extraction_method: str  # "native" or "ocr"


@dataclass(slots=True)
class PDFExtractionResult:
    """Full hybrid extraction summary for an uploaded PDF."""

    document_id: str
    filename: str
    total_pages: int
    processed_pages: int
    native_text_pages: int
    ocr_pages: int
    failed_pages: int
    pages: list[ExtractedPage]
    empty_page_numbers: list[int] = field(default_factory=list)
    failed_page_numbers: list[int] = field(default_factory=list)
    total_characters: int = 0
    partial_indexing: bool = False
    page_limit_applied: int | None = None
    warnings: list[str] = field(default_factory=list)


def _normalize_page_text(raw_text: str) -> str:
    """Clean excessive whitespace while preserving readable line and paragraph structure."""
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _ocr_single_page(
    page: pymupdf.Page,
    page_number: int,
    ocr_dpi: int,
    ocr_language: str,
) -> str:
    """Render one page to RGB image, run Tesseract OCR, and release image memory immediately."""
    pix: pymupdf.Pixmap | None = None
    img: Image.Image | None = None
    try:
        pix = page.get_pixmap(dpi=ocr_dpi, alpha=False)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        # Release PyMuPDF pixel buffer before running OCR so only one image copy is retained.
        pix = None
        raw_ocr = pytesseract.image_to_string(img, lang=ocr_language) or ""
        return _normalize_page_text(raw_ocr)
    finally:
        pix = None
        if img is not None:
            img.close()


def extract_text_from_pdf(
    pdf_path: Path,
    document_id: str,
    filename: str,
    min_page_text_chars: int = settings.MIN_PAGE_TEXT_CHARS,
    max_pages_to_process: int = settings.MAX_PAGES_TO_PROCESS,
    tesseract_cmd: str = settings.TESSERACT_CMD,
    ocr_language: str = settings.OCR_LANGUAGE,
    ocr_dpi: int = settings.OCR_DPI,
    on_progress: Callable[[int, int, int, int, int], None] | None = None,
) -> PDFExtractionResult:
    """Extract text sequentially per page: native PyMuPDF first, Tesseract OCR fallback second.

    Renders and OCRs at most one page at a time and releases image buffers immediately so
    memory stays bounded even on large (100-200 MB) scanned PDFs.
    """
    if not pdf_path.exists():
        raise PDFExtractionError(f"PDF file not found on disk: {pdf_path}")

    pytesseract.pytesseract.tesseract_cmd = tesseract_cmd

    pages: list[ExtractedPage] = []
    empty_page_numbers: list[int] = []
    failed_page_numbers: list[int] = []
    native_text_pages = 0
    ocr_pages = 0
    failed_pages = 0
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

            if max_pages_to_process > 0:
                pages_to_process = min(total_pages, max_pages_to_process)
            else:
                pages_to_process = total_pages

            partial_indexing = pages_to_process < total_pages
            page_limit_applied = max_pages_to_process if partial_indexing else None

            logger.info(
                "Starting hybrid PDF extraction for document_id=%s (%s): "
                "processing %d of %d total pages (ocr_lang=%s, ocr_dpi=%d)",
                document_id,
                filename,
                pages_to_process,
                total_pages,
                ocr_language,
                ocr_dpi,
            )

            for page_idx in range(pages_to_process):
                page_number = page_idx + 1
                page: pymupdf.Page | None = doc.load_page(page_idx)
                try:
                    native_text = _normalize_page_text(page.get_text("text") or "")

                    if len(native_text) >= min_page_text_chars:
                        char_count = len(native_text)
                        total_characters += char_count
                        native_text_pages += 1
                        pages.append(
                            ExtractedPage(
                                page_number=page_number,
                                text=native_text,
                                char_count=char_count,
                                extraction_method="native",
                            )
                        )
                    else:
                        if not Path(tesseract_cmd).exists():
                            raise PDFExtractionError(
                                f"Tesseract executable not found at '{tesseract_cmd}'. "
                                "Verify TESSERACT_CMD in your configuration."
                            )

                        try:
                            ocr_text = _ocr_single_page(
                                page=page,
                                page_number=page_number,
                                ocr_dpi=ocr_dpi,
                                ocr_language=ocr_language,
                            )
                            if len(ocr_text) >= min_page_text_chars:
                                char_count = len(ocr_text)
                                total_characters += char_count
                                ocr_pages += 1
                                pages.append(
                                    ExtractedPage(
                                        page_number=page_number,
                                        text=ocr_text,
                                        char_count=char_count,
                                        extraction_method="ocr",
                                    )
                                )
                                logger.info(
                                    "document_id=%s page %d/%d extracted via OCR (%d chars)",
                                    document_id,
                                    page_number,
                                    pages_to_process,
                                    char_count,
                                )
                            else:
                                empty_page_numbers.append(page_number)
                                logger.warning(
                                    "document_id=%s page %d/%d yielded insufficient text after OCR (%d chars)",
                                    document_id,
                                    page_number,
                                    pages_to_process,
                                    len(ocr_text),
                                )
                        except pytesseract.TesseractNotFoundError as exc:
                            raise PDFExtractionError(
                                f"Tesseract executable could not be run at '{tesseract_cmd}': {exc}"
                            ) from exc
                        except Exception as exc:
                            failed_pages += 1
                            failed_page_numbers.append(page_number)
                            logger.exception(
                                "OCR failed on document_id=%s page %d/%d: %s",
                                document_id,
                                page_number,
                                pages_to_process,
                                exc,
                            )
                finally:
                    page = None

                if on_progress:
                    on_progress(
                        page_number,
                        pages_to_process,
                        native_text_pages,
                        ocr_pages,
                        failed_pages,
                    )

    except PDFExtractionError:
        raise
    except Exception as exc:
        raise PDFExtractionError(
            f"Failed to read PDF '{filename}'. The file may be corrupted or invalid: {exc}"
        ) from exc

    if partial_indexing:
        partial_msg = (
            f"Partial indexing active: processed first {pages_to_process} of {total_pages} "
            f"page(s) (MAX_PAGES_TO_PROCESS={max_pages_to_process}). "
            "Set MAX_PAGES_TO_PROCESS=0 to index all pages."
        )
        warnings.append(partial_msg)
        logger.warning("document_id=%s: %s", document_id, partial_msg)

    if failed_page_numbers:
        sample_failed = ", ".join(str(p) for p in failed_page_numbers[:10])
        suffix = "..." if len(failed_page_numbers) > 10 else ""
        fail_msg = (
            f"OCR failed on {failed_pages} page(s) (pages: {sample_failed}{suffix})."
        )
        warnings.append(fail_msg)

    if empty_page_numbers:
        sample_empty = ", ".join(str(p) for p in empty_page_numbers[:10])
        suffix = "..." if len(empty_page_numbers) > 10 else ""
        empty_msg = (
            f"{len(empty_page_numbers)} page(s) contained little or no readable text "
            f"even after OCR fallback (pages: {sample_empty}{suffix}) and were skipped."
        )
        warnings.append(empty_msg)
        logger.warning("document_id=%s: %s", document_id, empty_msg)

    if not pages:
        raise ScannedPDFError(
            filename=filename,
            total_pages=total_pages,
            processed_pages=pages_to_process,
            failed_pages=failed_pages,
        )

    logger.info(
        "Extraction summary for document_id=%s (%s): total_pages=%d, processed_pages=%d, "
        "native_pages=%d, ocr_pages=%d, failed_pages=%d, extracted_chars=%d",
        document_id,
        filename,
        total_pages,
        pages_to_process,
        native_text_pages,
        ocr_pages,
        failed_pages,
        total_characters,
    )

    return PDFExtractionResult(
        document_id=document_id,
        filename=filename,
        total_pages=total_pages,
        processed_pages=pages_to_process,
        native_text_pages=native_text_pages,
        ocr_pages=ocr_pages,
        failed_pages=failed_pages,
        pages=pages,
        empty_page_numbers=empty_page_numbers,
        failed_page_numbers=failed_page_numbers,
        total_characters=total_characters,
        partial_indexing=partial_indexing,
        page_limit_applied=page_limit_applied,
        warnings=warnings,
    )
