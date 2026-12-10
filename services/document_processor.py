"""Document text extraction and local RapidOCR support for PDF, DOCX, TXT, and image files."""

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
from services.ocr_service import OCRService

_DOCX_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
_MAX_OCR_PDF_PAGES = 40
_MIN_OCR_NON_WS_CHARS = 5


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
    """Extracts text, page metadata, and local OCR text from supported study materials."""

    def __init__(
        self,
        ocr_service: Optional[OCRService] = None,
        enable_ocr: bool = True,
    ) -> None:
        self.enable_ocr = bool(enable_ocr)
        self.ocr_service = ocr_service if ocr_service is not None else OCRService()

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

    def _run_pdf_ocr(self, pdf_doc: Any, page_count: int) -> Optional[ExtractionResult]:
        """Render scanned PDF pages locally and extract text via RapidOCR."""
        if not self.enable_ocr or not self.ocr_service.is_available():
            return None

        ocr_pages: List[Dict[str, Any]] = []
        formatted_sections: List[str] = []
        total_non_ws = 0
        pages_to_scan = min(page_count, _MAX_OCR_PDF_PAGES)

        for page_index in range(pages_to_scan):
            page = pdf_doc.load_page(page_index)
            pix = page.get_pixmap(dpi=180)
            png_bytes = pix.tobytes("png")
            text = self.ocr_service.extract_text_from_image_bytes(png_bytes)
            non_ws = len("".join(text.split()))
            total_non_ws += non_ws

            page_num = page_index + 1
            ocr_pages.append({"page": page_num, "text": text})
            if text:
                formatted_sections.append(f"--- Page {page_num} ---\n{text}")

        if total_non_ws < _MIN_OCR_NON_WS_CHARS:
            return None

        trunc_note = (
            f" (first {_MAX_OCR_PDF_PAGES} of {page_count} pages)"
            if page_count > _MAX_OCR_PDF_PAGES
            else ""
        )
        return ExtractionResult(
            processing_status=STATUS_PROCESSED,
            status_message=(
                f"Extracted text from {pages_to_scan} scanned PDF page(s) using local OCR{trunc_note}."
            ),
            extracted_text="\n\n".join(formatted_sections),
            extracted_pages=ocr_pages,
            page_count=page_count,
            requires_ocr=False,
        )

    def _run_docx_embedded_image_ocr(self, file_bytes: bytes) -> Optional[ExtractionResult]:
        """Run local OCR on embedded images inside an image-only DOCX archive."""
        if not self.enable_ocr or not self.ocr_service.is_available():
            return None

        ocr_pages: List[Dict[str, Any]] = []
        formatted_sections: List[str] = []
        total_non_ws = 0

        try:
            with zipfile.ZipFile(io.BytesIO(file_bytes)) as zf:
                media_names = sorted(
                    name
                    for name in zf.namelist()
                    if name.startswith("word/media/")
                    and Path(name).suffix.lower() in _DOCX_IMAGE_EXTS
                )
                for idx, media_name in enumerate(media_names[:_MAX_OCR_PDF_PAGES], start=1):
                    img_bytes = zf.read(media_name)
                    text = self.ocr_service.extract_text_from_image_bytes(img_bytes)
                    non_ws = len("".join(text.split()))
                    if non_ws > 0:
                        total_non_ws += non_ws
                        page_num = len(ocr_pages) + 1
                        ocr_pages.append({"page": page_num, "text": text})
                        formatted_sections.append(f"--- Page {page_num} ---\n{text}")
        except Exception:
            return None

        if total_non_ws < _MIN_OCR_NON_WS_CHARS:
            return None

        return ExtractionResult(
            processing_status=STATUS_PROCESSED,
            status_message=(
                f"Extracted text from {len(ocr_pages)} embedded image(s) in Word document using local OCR."
            ),
            extracted_text="\n\n".join(formatted_sections),
            extracted_pages=ocr_pages,
            page_count=len(ocr_pages),
            requires_ocr=False,
        )

    def _process_pdf(self, file_bytes: bytes) -> ExtractionResult:
        """Extract page-preserving text from PDF using PyMuPDF, falling back to local OCR for scans."""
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
            is_scanned = total_non_ws_chars < SCANNED_PDF_MIN_TOTAL_CHARS or (
                avg_chars < (SCANNED_PDF_MIN_CHARS_PER_PAGE / 2.0)
                and pages_with_substantial_text == 0
            )

            if is_scanned:
                ocr_result = self._run_pdf_ocr(pdf_doc, page_count)
                if ocr_result is not None:
                    return ocr_result

                return ExtractionResult(
                    processing_status=STATUS_PENDING_OCR,
                    status_message=(
                        "No readable text was detected in this scanned PDF by local OCR. "
                        "The original file has been saved and marked as Needs Attention."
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
        """Extract text from paragraphs, tables, content controls, and embedded images via local OCR."""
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

            # Fallback: extract text from nested text boxes or drawing elements if body traversal missed it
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
                    ocr_result = self._run_docx_embedded_image_ocr(file_bytes)
                    if ocr_result is not None:
                        return ocr_result

                    return ExtractionResult(
                        processing_status=STATUS_PENDING_OCR,
                        status_message=(
                            "This Word document contains images with no readable text detected by local OCR."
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
        """Validate an image file and extract text locally with RapidOCR when readable text is present."""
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

        if self.enable_ocr and self.ocr_service.is_available():
            ocr_text = self.ocr_service.extract_text_from_image_bytes(file_bytes)
            if len("".join(ocr_text.split())) >= _MIN_OCR_NON_WS_CHARS:
                return ExtractionResult(
                    processing_status=STATUS_PROCESSED,
                    status_message="Extracted text from image using local OCR.",
                    extracted_text=f"--- Page 1 ---\n{ocr_text}",
                    extracted_pages=[{"page": 1, "text": ocr_text}],
                    page_count=1,
                    requires_ocr=False,
                )

        return ExtractionResult(
            processing_status=STATUS_PENDING_OCR,
            status_message=(
                "No readable text was detected in this image. "
                "The original file has been saved and marked as Needs Attention."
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
