"""Unit tests for document validation, filename sanitization, and path security."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.conftest import make_docx_bytes, make_image_bytes, make_text_pdf
from utils.file_utils import (
    SecurityPathError,
    compute_sha256,
    format_file_size,
    safe_resolve_path,
    sanitize_filename,
)
from utils.validators import validate_document_metadata, validate_uploaded_file


def test_sanitize_filename_removes_traversal_and_unsafe_chars() -> None:
    assert sanitize_filename("../../etc/passwd") == "passwd"
    assert sanitize_filename("..\\..\\secret\\notes (final)!.PDF") == "notes_final.pdf"
    assert sanitize_filename("...hidden\x00file.txt") == "hiddenfile.txt"
    assert sanitize_filename("   .pdf") == "document.pdf"


def test_safe_resolve_path_blocks_directory_escape(tmp_path: Path) -> None:
    allowed = tmp_path / "student_1"
    allowed.mkdir()
    inside = allowed / "notes.pdf"
    assert safe_resolve_path(inside, allowed) == inside.resolve()

    escaped = allowed / ".." / "student_2" / "private.pdf"
    with pytest.raises(SecurityPathError):
        safe_resolve_path(escaped, allowed)


def test_validate_uploaded_file_accepts_supported_formats() -> None:
    pdf_bytes = make_text_pdf(["Algebra chapter 1 overview with equations and practice problems."])
    docx_bytes = make_docx_bytes(["Science study guide on ecosystems."])
    png_bytes = make_image_bytes("PNG")
    jpg_bytes = make_image_bytes("JPEG")

    assert validate_uploaded_file("algebra.pdf", pdf_bytes).is_valid
    assert validate_uploaded_file("guide.docx", docx_bytes).is_valid
    assert validate_uploaded_file("notes.txt", b"Quadratic formula notes").is_valid
    assert validate_uploaded_file("diagram.png", png_bytes).is_valid
    assert validate_uploaded_file("worksheet.jpg", jpg_bytes).is_valid
    assert validate_uploaded_file("worksheet.jpeg", jpg_bytes).is_valid


def test_validate_uploaded_file_rejects_bad_formats_sizes_and_spoofed_headers() -> None:
    # Unsupported extension
    res = validate_uploaded_file("script.exe", b"MZ\x90\x00")
    assert not res.is_valid
    assert "Unsupported file format" in res.error_message

    # Empty file
    res_empty = validate_uploaded_file("empty.txt", b"")
    assert not res_empty.is_valid
    assert "empty" in res_empty.error_message.lower()

    # Oversized file
    res_big = validate_uploaded_file("big.txt", b"a" * 2048, max_size_bytes=1024)
    assert not res_big.is_valid
    assert "maximum allowed size" in res_big.error_message.lower()

    # Spoofed PDF (invalid header)
    res_bad_pdf = validate_uploaded_file("fake.pdf", b"This is not a real PDF file")
    assert not res_bad_pdf.is_valid
    assert "corrupted" in res_bad_pdf.error_message.lower()

    # Binary bytes disguised as .txt
    res_bin_txt = validate_uploaded_file("binary.txt", b"hello\x00\x00world")
    assert not res_bin_txt.is_valid


def test_validate_document_metadata() -> None:
    assert validate_document_metadata("Mathematics", "Textbook", "Unit 1", "Intro").is_valid
    assert not validate_document_metadata("", "Textbook").is_valid
    assert not validate_document_metadata("Mathematics", "InvalidType").is_valid


def test_sha256_and_file_size_formatting() -> None:
    assert compute_sha256(b"abc") == compute_sha256(b"abc")
    assert compute_sha256(b"abc") != compute_sha256(b"abd")
    assert format_file_size(512) == "512 B"
    assert format_file_size(2048) == "2.0 KB"
    assert format_file_size(3 * 1024 * 1024) == "3.0 MB"
