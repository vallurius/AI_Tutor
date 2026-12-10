"""Unit tests for ChromaDB VectorStoreService, IndexingService, and RetrievalService."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from config import INDEX_STATUS_INDEXED, INDEX_STATUS_NOT_INDEXED, INDEX_STATUS_PENDING_OCR
from services.document_service import DocumentService
from services.indexing_service import IndexingService
from services.retrieval_service import RetrievalService
from services.student_service import StudentService
from services.vector_store_service import VectorStoreService
from tests.conftest import make_image_bytes, make_text_pdf


def test_indexing_deduplication_ocr_handling_and_persistence_across_restart(
    temp_env: Dict[str, Any],
) -> None:
    student_service: StudentService = temp_env["student_service"]
    document_service: DocumentService = temp_env["document_service"]
    indexing_service: IndexingService = temp_env["indexing_service"]
    vector_store: VectorStoreService = temp_env["vector_store"]
    vector_dir: Path = temp_env["vector_dir"]

    student = student_service.create_student(
        name="Maya",
        grade_level="Grade 8",
        subjects=["Mathematics"],
        learning_preferences=["Visual explanations"],
        onboarding_completed=True,
    )

    pdf_doc = document_service.upload_document(
        student_id=student["id"],
        filename="algebra_unit1.pdf",
        file_bytes=make_text_pdf(
            [
                "Linear equations describe straight lines using slope m and y-intercept b.",
                "Quadratic equations contain an x squared term and can be factored or solved with the quadratic formula.",
            ]
        ),
        subject="Mathematics",
        unit_chapter="Unit 1: Equations",
        material_type="Textbook",
    )
    img_doc = document_service.upload_document(
        student_id=student["id"],
        filename="handwritten_notes.png",
        file_bytes=make_image_bytes("PNG"),
        subject="Mathematics",
        unit_chapter="Unit 1: Equations",
        material_type="Class notes",
    )

    # First indexing run indexes the PDF and leaves image as pending_ocr
    summary1 = indexing_service.index_student_documents(student["id"], subject="Mathematics")
    assert summary1["indexed"] == 1
    assert summary1["pending_ocr"] == 1
    assert summary1["failed"] == 0
    assert summary1["total_chunks"] >= 2

    refreshed_pdf = document_service.get_document(pdf_doc["id"], student["id"])
    refreshed_img = document_service.get_document(img_doc["id"], student["id"])
    assert refreshed_pdf["indexing_status"] == INDEX_STATUS_INDEXED
    assert refreshed_img["indexing_status"] == INDEX_STATUS_PENDING_OCR

    initial_vector_count = vector_store.get_collection_stats(student_id=student["id"])["vector_count"]
    assert initial_vector_count == refreshed_pdf["chunk_count"]

    # Second run skips unchanged documents (no duplicate vectors!)
    summary2 = indexing_service.index_student_documents(student["id"], subject="Mathematics")
    assert summary2["indexed"] == 0
    assert summary2["skipped"] == 1
    assert summary2["pending_ocr"] == 1
    assert (
        vector_store.get_collection_stats(student_id=student["id"])["vector_count"]
        == initial_vector_count
    )

    # Forced subject reindex replaces vectors cleanly without duplicating count
    summary3 = indexing_service.reindex_subject(student["id"], "Mathematics")
    assert summary3["indexed"] == 1
    assert (
        vector_store.get_collection_stats(student_id=student["id"])["vector_count"]
        == initial_vector_count
    )

    # Simulate app restart with fresh persistent VectorStoreService instance
    restarted_vs = VectorStoreService(persist_directory=vector_dir)
    assert (
        restarted_vs.get_collection_stats(student_id=student["id"])["vector_count"]
        == initial_vector_count
    )


def test_semantic_retrieval_filters_citations_and_student_isolation(
    temp_env: Dict[str, Any],
) -> None:
    student_service: StudentService = temp_env["student_service"]
    document_service: DocumentService = temp_env["document_service"]
    indexing_service: IndexingService = temp_env["indexing_service"]
    retrieval_service: RetrievalService = temp_env["retrieval_service"]

    alice = student_service.create_student(
        name="Alice",
        grade_level="Grade 9",
        subjects=["Biology", "Mathematics"],
        learning_preferences=["Visual explanations"],
        onboarding_completed=True,
    )
    bob = student_service.create_student(
        name="Bob",
        grade_level="Grade 9",
        subjects=["Biology"],
        learning_preferences=["Practice-based learning"],
        onboarding_completed=True,
    )

    document_service.upload_document(
        student_id=alice["id"],
        filename="photosynthesis_guide.pdf",
        file_bytes=make_text_pdf(
            [
                "Photosynthesis converts sunlight, water, and carbon dioxide into glucose and oxygen in chloroplasts.",
                "Cellular respiration breaks down glucose in mitochondria to release ATP energy.",
            ]
        ),
        subject="Biology",
        unit_chapter="Unit 2: Cell Energy",
        material_type="Study guide",
    )
    document_service.upload_document(
        student_id=alice["id"],
        filename="biology_answer_key.txt",
        file_bytes=b"Answer Key Question 1: Chloroplasts perform photosynthesis and produce oxygen.",
        subject="Biology",
        unit_chapter="Unit 2: Cell Energy",
        material_type="Answer key",
    )
    document_service.upload_document(
        student_id=bob["id"],
        filename="bob_secret_biology.txt",
        file_bytes=b"Bob private notes about chloroplasts photosynthesis chlorophyll pigment.",
        subject="Biology",
        unit_chapter="Unit 9: Bob Only",
        material_type="Class notes",
    )

    indexing_service.index_student_documents(alice["id"])
    indexing_service.index_student_documents(bob["id"])

    # Retrieval for Alice MUST NEVER return Bob's document even on identical terms
    res_alice = retrieval_service.retrieve(
        student_id=alice["id"],
        query="chloroplasts photosynthesis glucose",
        subject="Biology",
        top_k=5,
    )
    assert res_alice["has_results"] is True
    assert all(hit.student_id == alice["id"] for hit in res_alice["results"])
    assert all("bob_secret" not in hit.document_name for hit in res_alice["results"])
    assert any("photosynthesis_guide.pdf" in c["formatted"] for c in res_alice["citations"])
    assert any(c["page_number"] == 1 for c in res_alice["citations"])

    # Exclude answer keys filter works cleanly for future assessment workflows
    res_no_ak = retrieval_service.retrieve(
        student_id=alice["id"],
        query="chloroplasts photosynthesis",
        subject="Biology",
        exclude_answer_keys=True,
        top_k=5,
    )
    assert res_no_ak["has_results"] is True
    assert all(not hit.is_answer_key for hit in res_no_ak["results"])

    # Non-matching unit returns empty gracefully
    res_empty = retrieval_service.retrieve(
        student_id=alice["id"],
        query="photosynthesis",
        subject="Biology",
        unit_chapter="Unit 99: Nonexistent",
    )
    assert res_empty["has_results"] is False
    assert res_empty["results"] == []


def test_document_and_student_deletion_cleanup_chroma_vectors(
    temp_env: Dict[str, Any],
) -> None:
    student_service: StudentService = temp_env["student_service"]
    document_service: DocumentService = temp_env["document_service"]
    indexing_service: IndexingService = temp_env["indexing_service"]
    vector_store: VectorStoreService = temp_env["vector_store"]

    student = student_service.create_student(
        name="Liam",
        grade_level="Grade 10",
        subjects=["Physics"],
        learning_preferences=["Real-world examples"],
        onboarding_completed=True,
    )
    doc1 = document_service.upload_document(
        student_id=student["id"],
        filename="kinematics.txt",
        file_bytes=b"Velocity is displacement over time. Acceleration is change in velocity over time.",
        subject="Physics",
        material_type="Class notes",
    )
    doc2 = document_service.upload_document(
        student_id=student["id"],
        filename="forces.txt",
        file_bytes=b"Newton's second law states that force equals mass times acceleration: F = ma.",
        subject="Physics",
        material_type="Formula sheet",
    )

    indexing_service.index_student_documents(student["id"])
    assert vector_store.count_document_vectors(student["id"], doc1["id"]) >= 1
    assert vector_store.count_document_vectors(student["id"], doc2["id"]) >= 1

    # Editing document metadata resets indexing status and removes stale vectors
    updated_doc1 = document_service.update_document_metadata(
        document_id=doc1["id"],
        student_id=student["id"],
        subject="Physics",
        unit_chapter="Unit 1: Motion",
        material_type="Study guide",
        description="Updated",
    )
    assert updated_doc1["indexing_status"] == INDEX_STATUS_NOT_INDEXED
    assert vector_store.count_document_vectors(student["id"], doc1["id"]) == 0

    # Reindex doc1 then delete doc1 -> its vectors disappear while doc2 stays
    indexing_service.index_document(student["id"], doc1["id"])
    assert vector_store.count_document_vectors(student["id"], doc1["id"]) >= 1

    document_service.delete_document(doc1["id"], student["id"])
    assert vector_store.count_document_vectors(student["id"], doc1["id"]) == 0
    assert vector_store.count_document_vectors(student["id"], doc2["id"]) >= 1

    # Confirmed student deletion removes ALL remaining vectors for that student
    student_service.delete_student(student["id"], confirmed=True)
    assert vector_store.get_collection_stats(student_id=student["id"])["vector_count"] == 0
