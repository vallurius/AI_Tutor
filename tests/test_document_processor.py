"""Unit tests for DocumentProcessor text extraction, page tracking, OCR detection, and error handling."""

from __future__ import annotations

from config import STATUS_FAILED, STATUS_PENDING_OCR, STATUS_PROCESSED
from services.document_processor import DocumentProcessor
from tests.conftest import (
    make_docx_bytes,
    make_image_bytes,
    make_password_pdf,
    make_scanned_pdf,
    make_text_pdf,
)


def test_pdf_extraction_preserves_page_numbers() -> None:
    processor = DocumentProcessor()
    pdf_bytes = make_text_pdf(
        [
            "Page one covers linear equations and slope-intercept form y = mx + b.",
            "Page two covers systems of equations and substitution methods in detail.",
        ]
    )

    result = processor.process_file(pdf_bytes, "algebra_notes.pdf")

    assert result.processing_status == STATUS_PROCESSED
    assert result.requires_ocr is False
    assert result.page_count == 2
    assert len(result.extracted_pages) == 2
    assert result.extracted_pages[0]["page"] == 1
    assert "linear equations" in result.extracted_pages[0]["text"]
    assert result.extracted_pages[1]["page"] == 2
    assert "substitution methods" in result.extracted_pages[1]["text"]
    assert "--- Page 1 ---" in result.extracted_text
    assert "--- Page 2 ---" in result.extracted_text


def test_scanned_pdf_detected_as_pending_ocr() -> None:
    processor = DocumentProcessor()
    scanned_bytes = make_scanned_pdf(num_pages=3)

    result = processor.process_file(scanned_bytes, "scanned_worksheet.pdf")

    assert result.processing_status == STATUS_PENDING_OCR
    assert result.requires_ocr is True
    assert result.page_count == 3
    assert "OCR" in result.status_message


def test_password_protected_pdf_handled_gracefully() -> None:
    processor = DocumentProcessor()
    locked_bytes = make_password_pdf(
        "Confidential exam review guide with formulas.", password="mypassword"
    )

    result = processor.process_file(locked_bytes, "locked_exam.pdf")

    assert result.processing_status == STATUS_FAILED
    assert "password-protected" in result.status_message.lower()


def test_corrupted_pdf_handled_gracefully() -> None:
    processor = DocumentProcessor()
    corrupted = b"%PDF-1.7\n%%corrupted garbage bytes not valid xref"

    result = processor.process_file(corrupted, "broken.pdf")

    assert result.processing_status == STATUS_FAILED
    assert result.status_message


def test_docx_extraction_paragraphs_tables_and_page_breaks() -> None:
    processor = DocumentProcessor()
    docx_bytes = make_docx_bytes(
        paragraphs=[
            "Chapter 1: States of Matter — solids, liquids, and gases.",
            "Chapter 2: Chemical Reactions and conservation of mass.",
        ],
        table_rows=[
            ["Element", "Symbol"],
            ["Hydrogen", "H"],
            ["Oxygen", "O"],
        ],
        add_page_break_after_first=True,
    )

    result = processor.process_file(docx_bytes, "chemistry_guide.docx")

    assert result.processing_status == STATUS_PROCESSED
    assert result.requires_ocr is False
    assert result.page_count == 2
    assert "States of Matter" in result.extracted_pages[0]["text"]
    assert "Chemical Reactions" in result.extracted_pages[1]["text"]
    assert "Hydrogen | H" in result.extracted_text


def test_corrupted_docx_handled_gracefully() -> None:
    processor = DocumentProcessor()
    result = processor.process_file(b"PK\x03\x04corrupted_zip_content", "bad.docx")

    assert result.processing_status == STATUS_FAILED
    assert "corrupted" in result.status_message.lower()


def test_txt_extraction_and_page_splitting() -> None:
    processor = DocumentProcessor()
    txt_bytes = "Page 1: World War II timeline.\fPage 2: Key treaties and outcomes.".encode("utf-8")

    result = processor.process_file(txt_bytes, "history_notes.txt")

    assert result.processing_status == STATUS_PROCESSED
    assert result.page_count == 2
    assert "World War II" in result.extracted_pages[0]["text"]
    assert "Key treaties" in result.extracted_pages[1]["text"]


def test_image_files_marked_pending_ocr_and_corrupt_image_fails() -> None:
    processor = DocumentProcessor()

    png_result = processor.process_file(make_image_bytes("PNG"), "formula_sheet.png")
    assert png_result.processing_status == STATUS_PENDING_OCR
    assert png_result.requires_ocr is True
    assert png_result.page_count == 1

    jpg_result = processor.process_file(make_image_bytes("JPEG"), "notes_photo.jpg")
    assert jpg_result.processing_status == STATUS_PENDING_OCR
    assert jpg_result.requires_ocr is True

    bad_img = processor.process_file(b"\x89PNG\r\n\x1a\ncorrupted", "broken.png")
    assert bad_img.processing_status == STATUS_FAILED


def test_build_preview_truncates_long_text() -> None:
    long_text = "word " * 500
    preview, truncated = DocumentProcessor.build_preview(long_text, max_chars=100)
    assert truncated is True
    assert len(preview) <= 105
    assert preview.endswith("…")


def test_docx_extracts_text_inside_content_controls_sdt() -> None:
    """Verify DOCX files wrapping paragraphs in Word <w:sdt> content controls extract cleanly."""
    import io
    import docx
    from docx.oxml import parse_xml

    doc = docx.Document()
    sdt_xml = (
        '<w:sdt xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        "<w:sdtContent><w:p><w:r><w:t>"
        "Unit 3: Quadratic Functions and Vertex Form y = a(x - h)^2 + k"
        "</w:t></w:r></w:p></w:sdtContent>"
        "</w:sdt>"
    )
    doc.element.body.append(parse_xml(sdt_xml))
    buf = io.BytesIO()
    doc.save(buf)

    processor = DocumentProcessor()
    result = processor.process_file(buf.getvalue(), "template_study_guide.docx")

    assert result.processing_status == STATUS_PROCESSED
    assert result.requires_ocr is False
    assert "Quadratic Functions" in result.extracted_text


def test_diagram_heavy_pdf_with_real_text_not_falsely_flagged_as_scanned() -> None:
    """A slide deck with several image-only pages plus a real text page should stay processed."""
    import fitz

    pdf = fitz.open()
    for _ in range(4):
        pdf.new_page()  # 4 diagram/blank pages
    text_page = pdf.new_page()
    text_page.insert_textbox(
        fitz.Rect(50, 50, 500, 700),
        "Unit 2: Laws of Motion — Force equals mass times acceleration (F = ma).",
        fontsize=11,
    )
    raw = pdf.tobytes()
    pdf.close()

    processor = DocumentProcessor()
    result = processor.process_file(raw, "physics_slides.pdf")

    assert result.processing_status == STATUS_PROCESSED
    assert result.requires_ocr is False
    assert "Laws of Motion" in result.extracted_text


def _make_text_image_bytes(text: str) -> bytes:
    """Render crisp black text on a white canvas for real local RapidOCR testing."""
    import io
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (700, 140), "white")
    draw = ImageDraw.Draw(img)
    draw.text((24, 50), text, fill="black")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_local_ocr_extracts_text_from_image_scanned_pdf_and_image_only_docx() -> None:
    """Verify real local RapidOCR extracts text from PNG, scanned PDF, and embedded DOCX images."""
    import io
    import docx
    import fitz

    img_bytes = _make_text_image_bytes("Linear Equations y = mx + b")
    processor = DocumentProcessor()

    # 1. PNG image with text
    img_res = processor.process_file(img_bytes, "notes_photo.png")
    assert img_res.processing_status == STATUS_PROCESSED
    assert img_res.requires_ocr is False
    assert "linear" in img_res.extracted_text.lower() or "equations" in img_res.extracted_text.lower()

    # 2. Scanned PDF containing only rendered text image
    pdf = fitz.open()
    page = pdf.new_page()
    page.insert_image(fitz.Rect(40, 40, 540, 160), stream=img_bytes)
    pdf_bytes = pdf.tobytes()
    pdf.close()

    pdf_res = processor.process_file(pdf_bytes, "scanned_algebra.pdf")
    assert pdf_res.processing_status == STATUS_PROCESSED
    assert pdf_res.requires_ocr is False
    assert pdf_res.page_count == 1
    assert len(pdf_res.extracted_pages) == 1

    # 3. Image-only DOCX containing embedded screenshot
    doc = docx.Document()
    doc.add_picture(io.BytesIO(img_bytes))
    docx_buf = io.BytesIO()
    doc.save(docx_buf)

    docx_res = processor.process_file(docx_buf.getvalue(), "screenshot_notes.docx")
    assert docx_res.processing_status == STATUS_PROCESSED
    assert docx_res.requires_ocr is False
    assert len(docx_res.extracted_pages) == 1


def test_reprocess_document_upgrades_pending_ocr_to_processed(temp_env) -> None:
    """Verify an existing Needs Attention document can be reprocessed with local OCR."""
    from services.document_processor import DocumentProcessor
    from services.document_service import DocumentService
    from services.ocr_service import OCRService

    student = temp_env["student_service"].create_student(
        name="Maya",
        grade_level="Grade 8",
        subjects=["Mathematics"],
        learning_preferences=["Visual explanations"],
        onboarding_completed=True,
    )

    # First upload with OCR disabled -> stored as pending_ocr
    doc_svc_no_ocr = DocumentService(
        db_manager=temp_env["db"],
        processor=DocumentProcessor(enable_ocr=False),
        upload_dir=temp_env["upload_dir"],
        extracted_dir=temp_env["extracted_dir"],
        vector_store=temp_env["vector_store"],
    )
    img_bytes = _make_text_image_bytes("Pythagorean Theorem a2 + b2 = c2")
    uploaded = doc_svc_no_ocr.upload_document(
        student_id=student["id"],
        filename="theorem.png",
        file_bytes=img_bytes,
        subject="Mathematics",
        material_type="Formula sheet",
    )
    assert uploaded["processing_status"] == STATUS_PENDING_OCR
    assert uploaded["requires_ocr"] is True

    # Reprocess with local OCR enabled -> upgrades cleanly to processed
    doc_svc_with_ocr = DocumentService(
        db_manager=temp_env["db"],
        processor=DocumentProcessor(
            ocr_service=OCRService(ocr_fn=lambda _b: "Pythagorean Theorem a^2 + b^2 = c^2"),
            enable_ocr=True,
        ),
        upload_dir=temp_env["upload_dir"],
        extracted_dir=temp_env["extracted_dir"],
        vector_store=temp_env["vector_store"],
    )
    reprocessed = doc_svc_with_ocr.reprocess_document(uploaded["id"], student["id"])
    assert reprocessed["processing_status"] == STATUS_PROCESSED
    assert reprocessed["requires_ocr"] is False
    assert "Pythagorean" in reprocessed["extracted_text"]
