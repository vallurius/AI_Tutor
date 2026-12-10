"""Document text extraction and OCR detection for PDF, DOCX, TXT, and image files."""

from __future__ import annotations

import io
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import docx
import fitz  # PyMuPDF
from PIL import Image, UnidentifiedImageError

from config import (
    DEFAULT_PREVIEW_CHAR_LIMIT,
    IMAGE_EXTENSIONS,
    SCANNED_PDF_MIN_CHARS_PER_PAGE,
    SCANNED_PDF_MIN_TOTAL_CHARS,
    STATUS_FAILED,
    STATUS_PENDING_OCR,
    STATUS_PROCESSED,
)


@dataclass
class ExtractionResult:
    """Structured output of document extraction ready for storage and future RAG."""

    processing_status: str
    status_message: str
    extracted_text: str = ""
    extracted_pages: List[Dict[str, Any]] = field(default_factory=list)
    page_count: Optional[int] = None
    requires_ocr: bool = False


class DocumentProcessor:
    """Extracts text and page metadata from supported study materials locally."""

    def process_file(self, file_bytes: bytes, filename: str) -> ExtractionResult:
        """Route file bytes to the appropriate extractor based on file extension."""
        extension = Path(filename).suffix.lower()

        if extension == ".pdf":
            return self._process_pdf(file_bytes)
        if extension == ".docx":
            return self._process_docx(file_bytes)
        if extension == ".txt":
            return self._process_txt(file_bytes)
        if extension in IMAGE_EXTENSIONS:
            return self._process_image(file_bytes)

        return ExtractionResult(
            processing_status=STATUS_FAILED,
            status_message=f"Unsupported file format '{extension}'.",
        )

    def _process_pdf(self, file_bytes: bytes) -> ExtractionResult:
        """Extract page-preserving text from PDF using PyMuPDF and detect scanned PDFs."""
        try:
            pdf_doc = fitz.open(stream=file_bytes, filetype="pdf")
        except Exception:
            return ExtractionResult(
                processing_status=STATUS_FAILED,
                status_message=(
                    "This PDF appears to be corrupted or unreadable. "
                    "Please try saving a fresh copy and uploading again."
                ),
            )

        try:
            if pdf_doc.needs_pass:
                return ExtractionResult(
                    processing_status=STATUS_FAILED,
                    status_message=(
                        "This PDF is password-protected. Please remove password protection "
                        "before uploading it to EduMind AI."
                    ),
                )

            page_count = len(pdf_doc)
            if page_count == 0:
                return ExtractionResult(
                    processing_status=STATUS_FAILED,
                    status_message="This PDF has no readable pages.",
                )

            pages: List[Dict[str, Any]] = []
            formatted_sections: List[str] = []
            total_non_ws_chars = 0
            pages_with_substantial_text = 0

            for page_index in range(page_count):
                page = pdf_doc.load_page(page_index)
                raw_text = (page.get_text("text") or "").strip()
                non_ws = len("".join(raw_text.split()))
                total_non_ws_chars += non_ws
                if non_ws >= SCANNED_PDF_MIN_CHARS_PER_PAGE:
                    pages_with_substantial_text += 1

                page_num = page_index + 1
                pages.append({"page": page_num, "text": raw_text})
                if raw_text:
                    formatted_sections.append(f"--- Page {page_num} ---\n{raw_text}")

            avg_chars = total_non_ws_chars / float(page_count)
            # Flag as scanned only when there is virtually no selectable text overall,
            # avoiding false positives on diagram-heavy slide decks or short formula sheets.
            is_scanned = total_non_ws_chars < SCANNED_PDF_MIN_TOTAL_CHARS or (
                avg_chars < (SCANNED_PDF_MIN_CHARS_PER_PAGE / 2.0)
                and pages_with_substantial_text == 0
            )

            if is_scanned:
                return ExtractionResult(
                    processing_status=STATUS_PENDING_OCR,
                    status_message=(
                        "Scanned or image-based PDF detected. The original file has been saved "
                        "and marked for OCR processing in a future update."
                    ),
                    extracted_text="",
                    extracted_pages=[],
                    page_count=page_count,
                    requires_ocr=True,
                )

            combined_text = "\n\n".join(formatted_sections)
            return ExtractionResult(
                processing_status=STATUS_PROCESSED,
                status_message=f"Successfully extracted text from {page_count} page(s).",
                extracted_text=combined_text,
                extracted_pages=pages,
                page_count=page_count,
                requires_ocr=False,
            )
        except Exception:
            return ExtractionResult(
                processing_status=STATUS_FAILED,
                status_message=(
                    "We could not read text from this PDF because the file appears damaged."
                ),
            )
        finally:
            pdf_doc.close()

    def _process_docx(self, file_bytes: bytes) -> ExtractionResult:
        """Extract text from paragraphs and tables in DOCX while tracking explicit page breaks."""
        try:
            document = docx.Document(io.BytesIO(file_bytes))
        except (zipfile.BadZipFile, Exception):
            return ExtractionResult(
                processing_status=STATUS_FAILED,
                status_message=(
                    "This Word document (.docx) appears to be corrupted, password-protected, "
                    "or not a valid DOCX file."
                ),
            )

        try:
            pages_chunks: List[List[str]] = [[]]
            body = document.element.body
            has_embedded_images = bool(body.xpath(".//*[local-name()='blip']"))

            def _walk_elements(container: Any) -> None:
                """Recursively traverse paragraphs, tables, and Word content controls (<w:sdt>)."""
                for child in container.iterchildren():
                    tag = child.tag.split("}")[-1]
                    if tag == "p":
                        has_page_break = bool(
                            child.xpath(
                                ".//*[local-name()='br' and @*[local-name()='type']='page'] "
                                "| .//*[local-name()='lastRenderedPageBreak']"
                            )
                        )
                        text_parts = [
                            t.text for t in child.xpath(".//*[local-name()='t']") if t.text
                        ]
                        para_text = "".join(text_parts).strip()

                        if has_page_break and pages_chunks[-1]:
                            pages_chunks.append([])
                        if para_text:
                            pages_chunks[-1].append(para_text)

                    elif tag == "tbl":
                        row_lines: List[str] = []
                        for tr in child.xpath("./*[local-name()='tr']"):
                            cell_texts: List[str] = []
                            for tc in tr.xpath("./*[local-name()='tc']"):
                                t_nodes = [
                                    t.text
                                    for t in tc.xpath(".//*[local-name()='t']")
                                    if t.text
                                ]
                                cell_texts.append("".join(t_nodes).strip())
                            row_str = " | ".join(cell_texts).strip(" |")
                            if row_str:
                                row_lines.append(row_str)
                        if row_lines:
                            pages_chunks[-1].append("\n".join(row_lines))

                    elif tag in ("sdt", "sdtContent", "customXml", "smartTag"):
                        _walk_elements(child)

            _walk_elements(body)

            # Fallback: extract text from headers/footers or nested text boxes if body had none
            if not any(pages_chunks):
                fallback_texts = [
                    t.text.strip()
                    for t in body.xpath(".//*[local-name()='t']")
                    if t.text and t.text.strip()
                ]
                if fallback_texts:
                    pages_chunks[0].append(" ".join(fallback_texts))

            non_empty_pages: List[Dict[str, Any]] = []
            formatted_sections: List[str] = []
            for idx, lines in enumerate(pages_chunks, start=1):
                page_text = "\n".join(lines).strip()
                if page_text:
                    non_empty_pages.append({"page": idx, "text": page_text})
                    formatted_sections.append(f"--- Page {idx} ---\n{page_text}")

            total_non_ws = sum(len("".join(p["text"].split())) for p in non_empty_pages)

            if total_non_ws == 0:
                if has_embedded_images:
                    return ExtractionResult(
                        processing_status=STATUS_PENDING_OCR,
                        status_message=(
                            "This DOCX contains images without selectable text. "
                            "It has been saved and marked for OCR in a future update."
                        ),
                        extracted_text="",
                        extracted_pages=[],
                        page_count=1,
                        requires_ocr=True,
                    )
                return ExtractionResult(
                    processing_status=STATUS_FAILED,
                    status_message="This DOCX document does not contain any readable text.",
                )

            page_count = len(non_empty_pages)
            combined_text = "\n\n".join(formatted_sections)
            return ExtractionResult(
                processing_status=STATUS_PROCESSED,
                status_message=f"Successfully extracted text from Word document ({page_count} page section(s)).",
                extracted_text=combined_text,
                extracted_pages=non_empty_pages,
                page_count=page_count,
                requires_ocr=False,
            )
        except Exception:
            return ExtractionResult(
                processing_status=STATUS_FAILED,
                status_message="We encountered an error reading this DOCX document.",
            )

    def _process_txt(self, file_bytes: bytes) -> ExtractionResult:
        """Decode plain text files with UTF-8 primary and fallback encodings."""
        decoded: Optional[str] = None
        for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
            try:
                decoded = file_bytes.decode(encoding)
                break
            except UnicodeDecodeError:
                continue

        if decoded is None:
            return ExtractionResult(
                processing_status=STATUS_FAILED,
                status_message="Could not decode this text file. Please save it as UTF-8.",
            )

        cleaned = decoded.replace("\r\n", "\n").replace("\r", "\n").strip()
        if not cleaned:
            return ExtractionResult(
                processing_status=STATUS_FAILED,
                status_message="This text file contains no readable text.",
            )

        raw_pages = [segment.strip() for segment in cleaned.split("\f") if segment.strip()]
        pages: List[Dict[str, Any]] = []
        formatted_sections: List[str] = []
        for idx, segment in enumerate(raw_pages, start=1):
            pages.append({"page": idx, "text": segment})
            formatted_sections.append(f"--- Page {idx} ---\n{segment}")

        page_count = len(pages)
        combined = "\n\n".join(formatted_sections)
        return ExtractionResult(
            processing_status=STATUS_PROCESSED,
            status_message=f"Successfully extracted text ({page_count} page(s)).",
            extracted_text=combined,
            extracted_pages=pages,
            page_count=page_count,
            requires_ocr=False,
        )

    def _process_image(self, file_bytes: bytes) -> ExtractionResult:
        """Validate an image file and mark it as pending OCR."""
        try:
            with Image.open(io.BytesIO(file_bytes)) as img:
                img.verify()
        except (UnidentifiedImageError, Exception):
            return ExtractionResult(
                processing_status=STATUS_FAILED,
                status_message=(
                    "This image file appears to be corrupted or unreadable. "
                    "Please upload a valid PNG or JPG image."
                ),
            )

        return ExtractionResult(
            processing_status=STATUS_PENDING_OCR,
            status_message=(
                "Image saved successfully. OCR text extraction will be processed "
                "in a future update."
            ),
            extracted_text="",
            extracted_pages=[],
            page_count=1,
            requires_ocr=True,
        )

    @staticmethod
    def build_preview(
        extracted_text: str, max_chars: int = DEFAULT_PREVIEW_CHAR_LIMIT
    ) -> Tuple[str, bool]:
        """Return a trimmed preview of extracted text and whether it was truncated."""
        text = (extracted_text or "").strip()
        if len(text) <= max_chars:
            return text, False
        return text[:max_chars].rstrip() + "…", True
