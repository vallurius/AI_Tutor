"""Shared pytest fixtures and synthetic file builders for EduMind AI tests."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Dict, List

import docx
import fitz  # PyMuPDF
import pytest
from PIL import Image

from database.db_manager import DatabaseManager
from services.document_processor import DocumentProcessor
from services.document_service import DocumentService
from services.student_service import StudentService


@pytest.fixture()
def temp_env(tmp_path: Path) -> Dict[str, Any]:
    """Provide isolated SQLite DB, storage dirs, and initialized services per test."""
    db_path = tmp_path / "storage" / "test_edumind.db"
    upload_dir = tmp_path / "storage" / "uploads"
    extracted_dir = tmp_path / "storage" / "extracted"
    upload_dir.mkdir(parents=True, exist_ok=True)
    extracted_dir.mkdir(parents=True, exist_ok=True)

    db = DatabaseManager(db_path=db_path)
    student_service = StudentService(
        db_manager=db,
        upload_dir=upload_dir,
        extracted_dir=extracted_dir,
    )
    processor = DocumentProcessor()
    document_service = DocumentService(
        db_manager=db,
        processor=processor,
        upload_dir=upload_dir,
        extracted_dir=extracted_dir,
    )
    return {
        "db_path": db_path,
        "upload_dir": upload_dir,
        "extracted_dir": extracted_dir,
        "db": db,
        "student_service": student_service,
        "processor": processor,
        "document_service": document_service,
    }


def make_text_pdf(pages: List[str]) -> bytes:
    """Create a valid multi-page PDF containing selectable text."""
    pdf = fitz.open()
    for content in pages:
        page = pdf.new_page()
        page.insert_text((72, 72), content, fontsize=12)
    raw = pdf.tobytes()
    pdf.close()
    return raw


def make_scanned_pdf(num_pages: int = 2) -> bytes:
    """Create a valid PDF whose pages contain only raster images (no text layer)."""
    pdf = fitz.open()
    img = Image.new("RGB", (200, 100), color=(240, 240, 255))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    png_bytes = buf.getvalue()

    for _ in range(num_pages):
        page = pdf.new_page()
        page.insert_image(fitz.Rect(50, 50, 250, 150), stream=png_bytes)
    raw = pdf.tobytes()
    pdf.close()
    return raw


def make_password_pdf(text: str, password: str = "secret123") -> bytes:
    """Create an encrypted password-protected PDF."""
    pdf = fitz.open()
    page = pdf.new_page()
    page.insert_text((72, 72), text, fontsize=12)
    raw = pdf.tobytes(
        encryption=fitz.PDF_ENCRYPT_AES_256,
        user_pw=password,
        owner_pw=password,
    )
    pdf.close()
    return raw


def make_docx_bytes(
    paragraphs: List[str],
    table_rows: List[List[str]] = None,
    add_page_break_after_first: bool = False,
) -> bytes:
    """Create a valid DOCX file in memory with optional tables and page break."""
    doc = docx.Document()
    for idx, para in enumerate(paragraphs):
        doc.add_paragraph(para)
        if add_page_break_after_first and idx == 0:
            doc.add_page_break()

    if table_rows:
        table = doc.add_table(rows=len(table_rows), cols=len(table_rows[0]))
        for r_idx, row in enumerate(table_rows):
            for c_idx, val in enumerate(row):
                table.cell(r_idx, c_idx).text = val

    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def make_image_bytes(fmt: str = "PNG") -> bytes:
    """Create a valid PNG or JPEG image in memory."""
    img = Image.new("RGB", (120, 80), color=(67, 56, 202))
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()
