"""Unit tests for Phase 2 ChunkingService and EmbeddingService."""

from __future__ import annotations

from typing import List

import pytest

from services.chunking_service import ChunkingService
from services.embedding_service import EmbeddingService, EmbeddingServiceError
from tests.conftest import deterministic_bag_of_words_embed


def test_chunking_preserves_headings_pages_metadata_and_deterministic_ids() -> None:
    chunker = ChunkingService(chunk_size=220, chunk_overlap=40)
    long_p1 = (
        "Chapter 1: Linear Equations\n\n"
        + ("A linear equation in slope-intercept form is written as y = mx + b. " * 6)
    )
    long_p2 = (
        "Chapter 2: Inequalities\n\n"
        + ("When multiplying or dividing an inequality by a negative number, reverse the sign. " * 5)
    )

    doc = {
        "id": 42,
        "student_id": 7,
        "subject": "Mathematics",
        "unit_chapter": "Unit 2: Algebra",
        "original_filename": "algebra_textbook.pdf",
        "material_type": "Textbook",
        "content_hash": "abcdef1234567890fedcba",
        "requires_ocr": False,
        "is_answer_key": False,
        "extracted_pages": [
            {"page": 1, "text": long_p1},
            {"page": 2, "text": long_p2},
        ],
    }

    chunks_first = chunker.chunk_document(doc)
    chunks_second = chunker.chunk_document(doc)

    assert len(chunks_first) >= 4
    # Deterministic IDs across repeated runs
    assert [c.chunk_id for c in chunks_first] == [c.chunk_id for c in chunks_second]
    assert len({c.chunk_id for c in chunks_first}) == len(chunks_first)

    # Every chunk retains full metadata and exact page attribution
    page_1_chunks = [c for c in chunks_first if c.page_number == 1]
    page_2_chunks = [c for c in chunks_first if c.page_number == 2]
    assert len(page_1_chunks) >= 2
    assert len(page_2_chunks) >= 2

    for chunk in chunks_first:
        assert chunk.student_id == 7
        assert chunk.document_id == 42
        assert chunk.subject == "Mathematics"
        assert chunk.unit_chapter == "Unit 2: Algebra"
        assert chunk.document_name == "algebra_textbook.pdf"
        assert chunk.material_type == "Textbook"
        assert chunk.content_hash == "abcdef1234567890fedcba"
        assert chunk.is_answer_key is False

    # Heading preserved on continuation chunks
    assert any("Chapter 1: Linear Equations" in c.text for c in page_1_chunks[1:])


def test_chunking_classifies_answer_keys_and_skips_ocr_documents() -> None:
    chunker = ChunkingService(chunk_size=500, chunk_overlap=50)

    ak_doc = {
        "id": 10,
        "student_id": 3,
        "subject": "Mathematics",
        "unit_chapter": "Unit 1",
        "original_filename": "quiz1_answers.txt",
        "material_type": "Answer key",
        "content_hash": "1122334455667788",
        "requires_ocr": False,
        "extracted_pages": [{"page": 1, "text": "1) x = 4  2) y = -2"}],
    }
    ak_chunks = chunker.chunk_document(ak_doc)
    assert len(ak_chunks) == 1
    assert ak_chunks[0].is_answer_key is True
    assert ak_chunks[0].to_chroma_metadata()["is_answer_key"] is True

    ocr_doc = dict(ak_doc, id=11, requires_ocr=True)
    assert chunker.chunk_document(ocr_doc) == []


def test_embedding_service_batches_and_reports_progress() -> None:
    batch_sizes_seen: List[int] = []

    def tracking_embed(batch: List[str]) -> List[List[float]]:
        batch_sizes_seen.append(len(batch))
        return deterministic_bag_of_words_embed(batch)

    embedder = EmbeddingService(
        model_name="test/mini",
        batch_size=3,
        embed_fn=tracking_embed,
    )
    progress_events: List[tuple] = []

    vectors = embedder.embed_texts(
        [f"concept {i}" for i in range(7)],
        on_progress=lambda done, total: progress_events.append((done, total)),
    )

    assert len(vectors) == 7
    assert batch_sizes_seen == [3, 3, 1]
    assert progress_events == [(3, 7), (6, 7), (7, 7)]


def test_embedding_service_handles_errors_gracefully() -> None:
    def failing_embed(_batch: List[str]) -> List[List[float]]:
        raise RuntimeError("Out of memory")

    embedder = EmbeddingService(model_name="test/fail", embed_fn=failing_embed)
    with pytest.raises(EmbeddingServiceError):
        embedder.embed_texts(["sample text"])

    with pytest.raises(EmbeddingServiceError):
        embedder.embed_query("   ")
