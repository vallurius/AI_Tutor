"""Orchestrates document chunking, local embedding generation, and persistent ChromaDB indexing."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

from config import (
    INDEX_STATUS_FAILED,
    INDEX_STATUS_INDEXED,
    INDEX_STATUS_INDEXING,
    INDEX_STATUS_PENDING_OCR,
    INDEXING_VERSION,
    STATUS_PENDING_OCR,
)
from database.db_manager import DatabaseManager
from services.chunking_service import ChunkingService
from services.embedding_service import EmbeddingService, EmbeddingServiceError
from services.student_service import NotFoundError, ServiceError
from services.vector_store_service import VectorStoreError, VectorStoreService


class IndexingService:
    """Indexes Phase 1 extracted documents into ChromaDB while tracking status in SQLite."""

    def __init__(
        self,
        db_manager: DatabaseManager,
        chunking_service: ChunkingService,
        embedding_service: EmbeddingService,
        vector_store: VectorStoreService,
        indexing_version: str = INDEXING_VERSION,
    ) -> None:
        self.db = db_manager
        self.chunker = chunking_service
        self.embedder = embedding_service
        self.vector_store = vector_store
        self.indexing_version = indexing_version

    def _is_already_indexed_and_current(self, doc: Dict[str, Any]) -> bool:
        """Check whether a document is already indexed with the current model and version."""
        if doc.get("indexing_status") != INDEX_STATUS_INDEXED:
            return False
        if doc.get("embedding_model") != self.embedder.model_name:
            return False
        if doc.get("indexing_version") != self.indexing_version:
            return False
        if int(doc.get("chunk_count") or 0) <= 0:
            return False
        return (
            self.vector_store.count_document_vectors(
                student_id=int(doc["student_id"]),
                document_id=int(doc["id"]),
            )
            > 0
        )

    def index_document(
        self,
        student_id: int,
        document_id: int,
        force_reindex: bool = False,
        on_batch_progress: Optional[Callable[[int, int], None]] = None,
    ) -> Dict[str, Any]:
        """Chunk, embed locally, and store a single document in ChromaDB."""
        doc = self.db.get_document(document_id=document_id, student_id=student_id)
        if doc is None:
            raise NotFoundError("Document not found for the selected student.")

        # OCR-required files must remain marked pending_ocr and not be treated as indexed
        if doc.get("requires_ocr") or doc.get("processing_status") == STATUS_PENDING_OCR:
            self.db.update_document_indexing_status(
                document_id=document_id,
                student_id=student_id,
                indexing_status=INDEX_STATUS_PENDING_OCR,
                chunk_count=0,
                embedding_model="",
                indexing_version="",
                indexing_error="",
            )
            return {
                "document_id": document_id,
                "filename": doc["original_filename"],
                "status": INDEX_STATUS_PENDING_OCR,
                "skipped": True,
                "chunk_count": 0,
                "message": "Requires OCR before text can be indexed.",
            }

        # Avoid regenerating embeddings for unchanged documents unless forced
        if not force_reindex and self._is_already_indexed_and_current(doc):
            return {
                "document_id": document_id,
                "filename": doc["original_filename"],
                "status": INDEX_STATUS_INDEXED,
                "skipped": True,
                "chunk_count": int(doc["chunk_count"]),
                "message": "Already indexed and unchanged.",
            }

        self.db.update_document_indexing_status(
            document_id=document_id,
            student_id=student_id,
            indexing_status=INDEX_STATUS_INDEXING,
            chunk_count=0,
            embedding_model=self.embedder.model_name,
            indexing_version=self.indexing_version,
            indexing_error="",
        )

        try:
            chunks = self.chunker.chunk_document(doc)
            if not chunks:
                err_msg = "No readable text chunks could be created from this document."
                self.db.update_document_indexing_status(
                    document_id=document_id,
                    student_id=student_id,
                    indexing_status=INDEX_STATUS_FAILED,
                    chunk_count=0,
                    indexing_error=err_msg,
                )
                return {
                    "document_id": document_id,
                    "filename": doc["original_filename"],
                    "status": INDEX_STATUS_FAILED,
                    "skipped": False,
                    "chunk_count": 0,
                    "message": err_msg,
                }

            texts = [c.text for c in chunks]
            embeddings = self.embedder.embed_texts(
                texts, on_progress=on_batch_progress
            )

            # Remove any prior vectors for this document before upserting fresh chunks
            self.vector_store.delete_document_vectors(student_id, document_id)
            stored_count = self.vector_store.upsert_chunks(chunks, embeddings)

            self.db.update_document_indexing_status(
                document_id=document_id,
                student_id=student_id,
                indexing_status=INDEX_STATUS_INDEXED,
                chunk_count=stored_count,
                embedding_model=self.embedder.model_name,
                indexing_version=self.indexing_version,
                indexing_error="",
            )
            return {
                "document_id": document_id,
                "filename": doc["original_filename"],
                "status": INDEX_STATUS_INDEXED,
                "skipped": False,
                "chunk_count": stored_count,
                "message": f"Indexed {stored_count} chunk(s) locally.",
            }
        except (EmbeddingServiceError, VectorStoreError, ServiceError) as exc:
            err_msg = str(exc)
            self.db.update_document_indexing_status(
                document_id=document_id,
                student_id=student_id,
                indexing_status=INDEX_STATUS_FAILED,
                chunk_count=0,
                indexing_error=err_msg,
            )
            return {
                "document_id": document_id,
                "filename": doc["original_filename"],
                "status": INDEX_STATUS_FAILED,
                "skipped": False,
                "chunk_count": 0,
                "message": err_msg,
            }
        except Exception:
            err_msg = "Unexpected error during local document indexing."
            self.db.update_document_indexing_status(
                document_id=document_id,
                student_id=student_id,
                indexing_status=INDEX_STATUS_FAILED,
                chunk_count=0,
                indexing_error=err_msg,
            )
            return {
                "document_id": document_id,
                "filename": doc["original_filename"],
                "status": INDEX_STATUS_FAILED,
                "skipped": False,
                "chunk_count": 0,
                "message": err_msg,
            }

    def index_student_documents(
        self,
        student_id: int,
        subject: Optional[str] = None,
        force_reindex: bool = False,
        on_progress: Optional[Callable[[int, int, str, str], None]] = None,
    ) -> Dict[str, Any]:
        """Index all documents (or one subject's documents) for a student."""
        docs = self.db.list_documents(
            student_id=student_id,
            subject=subject or "",
        )
        total = len(docs)
        summary: Dict[str, Any] = {
            "total": total,
            "indexed": 0,
            "skipped": 0,
            "pending_ocr": 0,
            "failed": 0,
            "total_chunks": 0,
            "errors": [],
            "results": [],
        }

        for idx, doc in enumerate(docs, start=1):
            if on_progress is not None:
                on_progress(idx - 1, total, doc["original_filename"], "processing")

            res = self.index_document(
                student_id=student_id,
                document_id=int(doc["id"]),
                force_reindex=force_reindex,
            )
            summary["results"].append(res)
            status = res["status"]

            if status == INDEX_STATUS_PENDING_OCR:
                summary["pending_ocr"] += 1
            elif status == INDEX_STATUS_INDEXED:
                summary["total_chunks"] += int(res["chunk_count"])
                if res["skipped"]:
                    summary["skipped"] += 1
                else:
                    summary["indexed"] += 1
            else:
                summary["failed"] += 1
                summary["errors"].append(f"{res['filename']}: {res['message']}")

            if on_progress is not None:
                on_progress(idx, total, doc["original_filename"], status)

        return summary

    def reindex_subject(
        self,
        student_id: int,
        subject: str,
        on_progress: Optional[Callable[[int, int, str, str], None]] = None,
    ) -> Dict[str, Any]:
        """Clear and rebuild all vector embeddings for a specific student subject."""
        self.vector_store.delete_subject_vectors(student_id=student_id, subject=subject)
        return self.index_student_documents(
            student_id=student_id,
            subject=subject,
            force_reindex=True,
            on_progress=on_progress,
        )

    def delete_document_index(self, student_id: int, document_id: int) -> int:
        """Delete vector embeddings for a removed document."""
        return self.vector_store.delete_document_vectors(student_id, document_id)

    def delete_student_index(self, student_id: int) -> int:
        """Delete all vector embeddings owned by a deleted student."""
        return self.vector_store.delete_student_vectors(student_id)
