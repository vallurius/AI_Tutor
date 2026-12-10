"""Unit tests for DocumentService, duplicate detection, RAG JSON persistence, and student isolation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import pytest

from config import STATUS_PENDING_OCR, STATUS_PROCESSED
from services.document_service import (
    DocumentAccessError,
    DocumentProcessingError,
    DocumentService,
    DuplicateDocumentError,
)
from services.student_service import StudentService
from tests.conftest import (
    make_image_bytes,
    make_password_pdf,
    make_scanned_pdf,
    make_text_pdf,
)


def _create_two_students(student_service: StudentService) -> tuple:
    alice = student_service.create_student(
        name="Alice",
        grade_level="Grade 7",
        subjects=["Mathematics", "Science"],
        learning_preferences=["Visual explanations"],
        onboarding_completed=True,
    )
    bob = student_service.create_student(
        name="Bob",
        grade_level="Grade 10",
        subjects=["Physics", "Mathematics"],
        learning_preferences=["Practice-based learning"],
        onboarding_completed=True,
    )
    return alice, bob


def test_duplicate_file_detection_per_student(temp_env: Dict[str, Any]) -> None:
    student_service: StudentService = temp_env["student_service"]
    document_service: DocumentService = temp_env["document_service"]
    alice, bob = _create_two_students(student_service)

    pdf_bytes = make_text_pdf(
        ["Pythagorean theorem: a squared plus b squared equals c squared for right triangles."]
    )

    first = document_service.upload_document(
        student_id=alice["id"],
        filename="pythagoras.pdf",
        file_bytes=pdf_bytes,
        subject="Mathematics",
        unit_chapter="Unit 4: Geometry",
        material_type="Study guide",
        description="Core theorem notes",
    )
    assert first["processing_status"] == STATUS_PROCESSED
    assert first["page_count"] == 1

    # Uploading identical content again for the SAME student (even with a new name) is blocked
    with pytest.raises(DuplicateDocumentError):
        document_service.upload_document(
            student_id=alice["id"],
            filename="pythagoras_copy.pdf",
            file_bytes=pdf_bytes,
            subject="Mathematics",
            material_type="Class notes",
        )

    # Uploading identical content for a DIFFERENT student is allowed (strict isolation)
    bob_doc = document_service.upload_document(
        student_id=bob["id"],
        filename="pythagoras.pdf",
        file_bytes=pdf_bytes,
        subject="Mathematics",
        material_type="Study guide",
    )
    assert bob_doc["student_id"] == bob["id"]
    assert bob_doc["id"] != first["id"]


def test_student_specific_document_isolation(temp_env: Dict[str, Any]) -> None:
    student_service: StudentService = temp_env["student_service"]
    document_service: DocumentService = temp_env["document_service"]
    alice, bob = _create_two_students(student_service)

    alice_doc = document_service.upload_document(
        student_id=alice["id"],
        filename="alice_algebra.txt",
        file_bytes=b"Alice private algebra notes on factoring polynomials.",
        subject="Mathematics",
        unit_chapter="Unit 2",
        material_type="Class notes",
    )
    bob_doc = document_service.upload_document(
        student_id=bob["id"],
        filename="bob_physics.txt",
        file_bytes=b"Bob physics lab notes on Newton's laws of motion.",
        subject="Physics",
        unit_chapter="Unit 1",
        material_type="Worksheet",
    )

    # Listing returns only the owning student's materials
    alice_list = document_service.list_documents(alice["id"])
    bob_list = document_service.list_documents(bob["id"])
    assert [d["id"] for d in alice_list] == [alice_doc["id"]]
    assert [d["id"] for d in bob_list] == [bob_doc["id"]]

    # SQL-injection-like search string cannot bypass student isolation
    injected = document_service.list_documents(
        alice["id"], search_query="' OR '1'='1"
    )
    assert injected == []

    # Cross-student read, update, download, and delete are blocked
    assert document_service.get_document(bob_doc["id"], alice["id"]) is None

    with pytest.raises(DocumentAccessError):
        document_service.update_document_metadata(
            document_id=bob_doc["id"],
            student_id=alice["id"],
            subject="Mathematics",
            unit_chapter="Hacked",
            material_type="Other",
            description="Should fail",
        )

    with pytest.raises(DocumentAccessError):
        document_service.get_document_download(bob_doc["id"], alice["id"])

    with pytest.raises(DocumentAccessError):
        document_service.delete_document(bob_doc["id"], alice["id"])

    # Bob's document remains completely intact
    assert document_service.get_document(bob_doc["id"], bob["id"]) is not None


def test_library_search_filters_metadata_edit_download_and_delete(
    temp_env: Dict[str, Any],
) -> None:
    student_service: StudentService = temp_env["student_service"]
    document_service: DocumentService = temp_env["document_service"]
    alice, _ = _create_two_students(student_service)

    doc1 = document_service.upload_document(
        student_id=alice["id"],
        filename="fractions_worksheet.txt",
        file_bytes=b"Adding and subtracting fractions with unlike denominators.",
        subject="Mathematics",
        unit_chapter="Unit 1: Fractions",
        material_type="Worksheet",
        description="Homework sheet",
    )
    doc2 = document_service.upload_document(
        student_id=alice["id"],
        filename="photosynthesis_diagram.png",
        file_bytes=make_image_bytes("PNG"),
        subject="Science",
        unit_chapter="Unit 3: Plants",
        material_type="Study guide",
    )
    doc3 = document_service.upload_document(
        student_id=alice["id"],
        filename="scanned_quiz.pdf",
        file_bytes=make_scanned_pdf(2),
        subject="Science",
        unit_chapter="Unit 3: Plants",
        material_type="Practice exam",
    )

    # Search by filename
    found_search = document_service.list_documents(alice["id"], search_query="fractions")
    assert [d["id"] for d in found_search] == [doc1["id"]]

    # Filter by subject, unit, and material type
    sci_docs = document_service.list_documents(alice["id"], subject="Science")
    assert len(sci_docs) == 2

    unit_docs = document_service.list_documents(alice["id"], unit_chapter="Unit 3: Plants")
    assert len(unit_docs) == 2

    type_docs = document_service.list_documents(alice["id"], material_type="Practice exam")
    assert [d["id"] for d in type_docs] == [doc3["id"]]

    # Stats reflect processed vs pending OCR accurately
    stats = document_service.get_student_stats(alice["id"])
    assert stats["total_documents"] == 3
    assert stats["processed_documents"] == 1
    assert stats["pending_documents"] == 2
    assert stats["pending_ocr_documents"] == 2
    assert stats["counts_by_subject"] == {"Mathematics": 1, "Science": 2}

    # Edit metadata and confirm extracted RAG JSON stays in sync
    updated = document_service.update_document_metadata(
        document_id=doc1["id"],
        student_id=alice["id"],
        subject="Mathematics",
        unit_chapter="Unit 2: Rational Numbers",
        material_type="Study guide",
        description="Updated summary",
    )
    assert updated["unit_chapter"] == "Unit 2: Rational Numbers"
    assert updated["material_type"] == "Study guide"

    rag_json = document_service.load_extracted_json(doc1["id"], alice["id"])
    assert rag_json is not None
    assert rag_json["unit_chapter"] == "Unit 2: Rational Numbers"
    assert "fractions" in rag_json["full_text"].lower()

    # Download returns original bytes
    dl_bytes, dl_name, _ = document_service.get_document_download(doc2["id"], alice["id"])
    assert dl_name == "photosynthesis_diagram.png"
    assert dl_bytes.startswith(b"\x89PNG\r\n\x1a\n")

    # Delete removes DB entry and disk files
    file_path = Path(doc1["file_path"])
    extracted_path = Path(doc1["extracted_path"])
    assert file_path.exists()
    assert extracted_path.exists()

    assert document_service.delete_document(doc1["id"], alice["id"]) is True
    assert document_service.get_document(doc1["id"], alice["id"]) is None
    assert not file_path.exists()
    assert not extracted_path.exists()


def test_password_protected_pdf_rejected_without_orphan_files(
    temp_env: Dict[str, Any],
) -> None:
    student_service: StudentService = temp_env["student_service"]
    document_service: DocumentService = temp_env["document_service"]
    alice, _ = _create_two_students(student_service)

    locked = make_password_pdf("Protected syllabus content.")
    with pytest.raises(DocumentProcessingError) as exc_info:
        document_service.upload_document(
            student_id=alice["id"],
            filename="protected.pdf",
            file_bytes=locked,
            subject="Mathematics",
            material_type="Textbook",
        )
    assert "password-protected" in str(exc_info.value).lower()
    assert document_service.list_documents(alice["id"]) == []

    # Ensure no orphan file was written to disk
    upload_dir = temp_env["upload_dir"]
    assert list(upload_dir.rglob("*")) == []
