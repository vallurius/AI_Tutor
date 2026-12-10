"""Shared pytest fixtures, synthetic file builders, deterministic test embeddings, and mock LLM helpers."""

from __future__ import annotations

import hashlib
import io
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import docx
import fitz  # PyMuPDF
import pytest
from PIL import Image

from database.db_manager import DatabaseManager
from services.chunking_service import ChunkingService
from services.curriculum_service import CurriculumService
from services.document_processor import DocumentProcessor
from services.document_service import DocumentService
from services.embedding_service import EmbeddingService
from services.indexing_service import IndexingService
from services.llm_service import GroqLLMService
from services.retrieval_service import RetrievalService
from services.student_service import StudentService
from services.vector_store_service import VectorStoreService


def deterministic_bag_of_words_embed(texts: List[str], dim: int = 64) -> List[List[float]]:
    """Fast, offline, semantically meaningful hashed word-vector embedder for automated tests."""
    vectors: List[List[float]] = []
    for text in texts:
        vec = [0.0] * dim
        tokens = re.findall(r"[a-z0-9]+", (text or "").lower())
        for tok in tokens:
            h = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16)
            vec[h % dim] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        vectors.append([v / norm for v in vec])
    return vectors


class FakeAIMessage:
    """Minimal stand-in for LangChain AIMessage with usage metadata."""

    def __init__(
        self,
        content: str,
        prompt_tokens: int = 120,
        completion_tokens: int = 240,
    ) -> None:
        self.content = content
        self.usage_metadata = {
            "input_tokens": prompt_tokens,
            "output_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        }


class MockChatGroq:
    """Scriptable mock LangChain ChatGroq client for deterministic offline tests."""

    def __init__(self, responses: List[Any]) -> None:
        self._responses = list(responses)
        self.calls: List[Any] = []

    def invoke(self, messages: Any) -> Any:
        self.calls.append(messages)
        if not self._responses:
            raise RuntimeError("MockChatGroq ran out of scripted responses.")
        next_item = self._responses.pop(0)
        if isinstance(next_item, Exception):
            raise next_item
        if isinstance(next_item, str):
            return FakeAIMessage(next_item)
        return next_item


@pytest.fixture()
def temp_env(tmp_path: Path) -> Dict[str, Any]:
    """Provide isolated SQLite DB, file storage, ChromaDB vector store, and all services."""
    db_path = tmp_path / "storage" / "test_edumind.db"
    upload_dir = tmp_path / "storage" / "uploads"
    extracted_dir = tmp_path / "storage" / "extracted"
    vector_dir = tmp_path / "storage" / "vector_db"
    upload_dir.mkdir(parents=True, exist_ok=True)
    extracted_dir.mkdir(parents=True, exist_ok=True)
    vector_dir.mkdir(parents=True, exist_ok=True)

    db = DatabaseManager(db_path=db_path)
    vector_store = VectorStoreService(
        persist_directory=vector_dir,
        embedding_model="test/deterministic-mini",
        indexing_version="1.0",
    )
    chunking_service = ChunkingService(chunk_size=300, chunk_overlap=50)
    embedding_service = EmbeddingService(
        model_name="test/deterministic-mini",
        batch_size=8,
        embed_fn=deterministic_bag_of_words_embed,
    )
    indexing_service = IndexingService(
        db_manager=db,
        chunking_service=chunking_service,
        embedding_service=embedding_service,
        vector_store=vector_store,
        indexing_version="1.0",
    )
    retrieval_service = RetrievalService(
        embedding_service=embedding_service,
        vector_store=vector_store,
    )
    student_service = StudentService(
        db_manager=db,
        upload_dir=upload_dir,
        extracted_dir=extracted_dir,
        vector_store=vector_store,
    )
    processor = DocumentProcessor()
    document_service = DocumentService(
        db_manager=db,
        processor=processor,
        upload_dir=upload_dir,
        extracted_dir=extracted_dir,
        vector_store=vector_store,
    )

    def make_curriculum_stack(
        responses: List[Any],
        max_chars_per_batch: int = 14000,
        max_retries: int = 2,
    ) -> Dict[str, Any]:
        mock_client = MockChatGroq(responses)
        llm_service = GroqLLMService(
            db_manager=db,
            model="mock-groq-llama",
            temperature=0.1,
            max_retries=max_retries,
            chat_client=mock_client,
            sleep_fn=lambda _s: None,
        )
        curr_service = CurriculumService(
            db_manager=db,
            llm_service=llm_service,
            analysis_version="1.0",
            max_chars_per_batch=max_chars_per_batch,
        )
        return {
            "mock_client": mock_client,
            "llm_service": llm_service,
            "curriculum_service": curr_service,
        }

    return {
        "db_path": db_path,
        "upload_dir": upload_dir,
        "extracted_dir": extracted_dir,
        "vector_dir": vector_dir,
        "db": db,
        "vector_store": vector_store,
        "chunking_service": chunking_service,
        "embedding_service": embedding_service,
        "indexing_service": indexing_service,
        "retrieval_service": retrieval_service,
        "student_service": student_service,
        "processor": processor,
        "document_service": document_service,
        "make_curriculum_stack": make_curriculum_stack,
    }


def make_text_pdf(pages: List[str]) -> bytes:
    """Create a valid multi-page PDF containing wrapped selectable text."""
    pdf = fitz.open()
    for content in pages:
        page = pdf.new_page()
        page.insert_textbox(fitz.Rect(50, 50, 545, 760), content, fontsize=10)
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
    table_rows: Optional[List[List[str]]] = None,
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
