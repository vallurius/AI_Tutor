"""Study material management service enforcing validation, hashing, extraction, and student isolation."""

from __future__ import annotations

import json
import mimetypes
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from config import (
    EXTRACTED_DIR,
    INDEX_STATUS_NOT_INDEXED,
    INDEX_STATUS_PENDING_OCR,
    MAX_UPLOAD_SIZE_BYTES,
    STATUS_FAILED,
    UPLOAD_DIR,
)
from database.db_manager import DatabaseManager
from services.document_processor import DocumentProcessor
from services.student_service import NotFoundError, ServiceError
from utils.file_utils import (
    SecurityPathError,
    compute_sha256,
    get_student_extracted_dir,
    get_student_upload_dir,
    read_safe_file_bytes,
    safe_delete_file,
    save_extracted_payload,
    save_uploaded_file,
)
from utils.validators import validate_document_metadata, validate_uploaded_file


class DocumentValidationError(ServiceError):
    """Raised when an uploaded file or its metadata fails validation."""


class DuplicateDocumentError(ServiceError):
    """Raised when a student uploads a file whose content hash already exists."""


class DocumentProcessingError(ServiceError):
    """Raised when a file cannot be processed (e.g., corrupted or password-protected)."""


class DocumentAccessError(ServiceError):
    """Raised when attempting unauthorized access to a document outside student scope."""


class DocumentService:
    """Coordinates secure upload, duplicate checking, extraction, library queries, and deletion."""

    def __init__(
        self,
        db_manager: DatabaseManager,
        processor: Optional[DocumentProcessor] = None,
        upload_dir: Path = UPLOAD_DIR,
        extracted_dir: Path = EXTRACTED_DIR,
        max_upload_size_bytes: int = MAX_UPLOAD_SIZE_BYTES,
        vector_store: Optional[Any] = None,
    ) -> None:
        self.db = db_manager
        self.processor = processor or DocumentProcessor()
        self.upload_dir = Path(upload_dir).resolve()
        self.extracted_dir = Path(extracted_dir).resolve()
        self.max_upload_size_bytes = int(max_upload_size_bytes)
        self.vector_store = vector_store

    def upload_document(
        self,
        student_id: int,
        filename: str,
        file_bytes: bytes,
        subject: str,
        material_type: str,
        unit_chapter: str = "",
        description: str = "",
    ) -> Dict[str, Any]:
        """Validate, deduplicate, extract, store, and index a student study material."""
        student = self.db.get_student(student_id)
        if student is None:
            raise NotFoundError("Selected student profile was not found.")

        meta_check = validate_document_metadata(
            subject=subject,
            material_type=material_type,
            unit_chapter=unit_chapter,
            description=description,
        )
        if not meta_check.is_valid:
            raise DocumentValidationError(meta_check.error_message)

        file_check = validate_uploaded_file(
            filename=filename,
            file_bytes=file_bytes,
            max_size_bytes=self.max_upload_size_bytes,
        )
        if not file_check.is_valid:
            raise DocumentValidationError(file_check.error_message)

        content_hash = compute_sha256(file_bytes)
        duplicate = self.db.find_document_by_hash(student_id, content_hash)
        if duplicate is not None:
            raise DuplicateDocumentError(
                f"Duplicate file detected: '{duplicate['original_filename']}' "
                f"(under {duplicate['subject']}) has identical content and is already in your library."
            )

        extraction = self.processor.process_file(file_bytes=file_bytes, filename=filename)
        if extraction.processing_status == STATUS_FAILED:
            raise DocumentProcessingError(extraction.status_message)

        cleaned_subject = " ".join(subject.strip().split())
        cleaned_unit = " ".join((unit_chapter or "").strip().split())
        cleaned_description = (description or "").strip()
        original_name = Path(filename.replace("\\", "/")).name
        extension = Path(original_name).suffix.lower()

        saved_path, stored_filename = save_uploaded_file(
            data=file_bytes,
            original_filename=original_name,
            base_upload_dir=self.upload_dir,
            student_id=student_id,
        )

        try:
            created = self.db.create_document(
                {
                    "student_id": student_id,
                    "original_filename": original_name,
                    "stored_filename": stored_filename,
                    "file_path": str(saved_path),
                    "extracted_path": "",
                    "file_extension": extension,
                    "file_size": len(file_bytes),
                    "content_hash": content_hash,
                    "subject": cleaned_subject,
                    "unit_chapter": cleaned_unit,
                    "material_type": material_type,
                    "description": cleaned_description,
                    "page_count": extraction.page_count,
                    "processing_status": extraction.processing_status,
                    "status_message": extraction.status_message,
                    "requires_ocr": extraction.requires_ocr,
                    "extracted_text": extraction.extracted_text,
                    "extracted_pages": extraction.extracted_pages,
                }
            )
        except Exception as exc:
            # Clean up orphan uploaded file on database failure
            student_upload_dir = get_student_upload_dir(self.upload_dir, student_id)
            safe_delete_file(saved_path, student_upload_dir)
            raise ServiceError(
                "Could not save document metadata. Please try uploading again."
            ) from exc

        # Persist structured extracted payload for future chunking, embeddings, and RAG
        extracted_payload = self._build_rag_ready_payload(created)
        extracted_file = save_extracted_payload(
            payload=extracted_payload,
            document_id=created["id"],
            base_extracted_dir=self.extracted_dir,
            student_id=student_id,
        )
        self.db.update_document_extracted_path(
            document_id=created["id"],
            student_id=student_id,
            extracted_path=str(extracted_file),
        )
        created["extracted_path"] = str(extracted_file)

        # Mark cached curriculum for this subject outdated when new materials arrive
        self.db.mark_curriculum_outdated(student_id=student_id, subject=cleaned_subject)
        return created

    @staticmethod
    def _build_rag_ready_payload(doc: Dict[str, Any]) -> Dict[str, Any]:
        """Build a normalized JSON payload ready for future chunking and RAG ingestion."""
        return {
            "schema_version": "1.0",
            "document_id": doc["id"],
            "student_id": doc["student_id"],
            "original_filename": doc["original_filename"],
            "subject": doc["subject"],
            "unit_chapter": doc["unit_chapter"],
            "material_type": doc["material_type"],
            "description": doc["description"],
            "page_count": doc["page_count"],
            "processing_status": doc["processing_status"],
            "requires_ocr": doc["requires_ocr"],
            "content_hash": doc["content_hash"],
            "upload_date": doc["upload_date"],
            "pages": doc["extracted_pages"],
            "full_text": doc["extracted_text"],
        }

    def list_documents(
        self,
        student_id: int,
        search_query: str = "",
        subject: str = "",
        unit_chapter: str = "",
        material_type: str = "",
        processing_status: str = "",
    ) -> List[Dict[str, Any]]:
        """Return documents belonging exclusively to student_id matching filters."""
        return self.db.list_documents(
            student_id=student_id,
            search_query=search_query,
            subject=subject,
            unit_chapter=unit_chapter,
            material_type=material_type,
            processing_status=processing_status,
        )

    def get_document(self, document_id: int, student_id: int) -> Optional[Dict[str, Any]]:
        """Retrieve a single document owned by student_id."""
        return self.db.get_document(document_id=document_id, student_id=student_id)

    def get_unique_units(self, student_id: int, subject: str = "") -> List[str]:
        """Return sorted non-empty unit/chapter values for a student's documents."""
        docs = self.db.list_documents(student_id=student_id, subject=subject)
        units = sorted({d["unit_chapter"] for d in docs if d["unit_chapter"]})
        return units

    def update_document_metadata(
        self,
        document_id: int,
        student_id: int,
        subject: str,
        unit_chapter: str,
        material_type: str,
        description: str,
    ) -> Dict[str, Any]:
        """Validate and update editable metadata for a document owned by student_id."""
        meta_check = validate_document_metadata(
            subject=subject,
            material_type=material_type,
            unit_chapter=unit_chapter,
            description=description,
        )
        if not meta_check.is_valid:
            raise DocumentValidationError(meta_check.error_message)

        previous = self.db.get_document(document_id=document_id, student_id=student_id)
        if previous is None:
            raise DocumentAccessError(
                "Document was not found for the selected student profile."
            )

        updated = self.db.update_document_metadata(
            document_id=document_id,
            student_id=student_id,
            subject=" ".join(subject.strip().split()),
            unit_chapter=" ".join((unit_chapter or "").strip().split()),
            material_type=material_type,
            description=(description or "").strip(),
        )
        if updated is None:
            raise DocumentAccessError(
                "Document was not found for the selected student profile."
            )

        # If metadata affecting RAG indexing or curriculum grouping changed, mark outdated
        metadata_changed = (
            previous["subject"] != updated["subject"]
            or previous["unit_chapter"] != updated["unit_chapter"]
            or previous["material_type"] != updated["material_type"]
        )
        if metadata_changed:
            self.db.mark_curriculum_outdated(student_id=student_id, subject=previous["subject"])
            self.db.mark_curriculum_outdated(student_id=student_id, subject=updated["subject"])
            if not updated.get("requires_ocr"):
                if self.vector_store is not None:
                    try:
                        self.vector_store.delete_document_vectors(student_id, document_id)
                    except Exception:
                        pass
                updated = (
                    self.db.update_document_indexing_status(
                        document_id=document_id,
                        student_id=student_id,
                        indexing_status=INDEX_STATUS_NOT_INDEXED,
                        chunk_count=0,
                    )
                    or updated
                )
            else:
                updated = (
                    self.db.update_document_indexing_status(
                        document_id=document_id,
                        student_id=student_id,
                        indexing_status=INDEX_STATUS_PENDING_OCR,
                        chunk_count=0,
                    )
                    or updated
                )

        # Keep extracted RAG payload metadata synchronized
        if updated.get("extracted_path"):
            try:
                payload = self._build_rag_ready_payload(updated)
                save_extracted_payload(
                    payload=payload,
                    document_id=updated["id"],
                    base_extracted_dir=self.extracted_dir,
                    student_id=student_id,
                )
            except Exception:
                # Non-fatal if JSON sync fails; SQLite remains source of truth
                pass

        return updated

    def get_document_download(
        self, document_id: int, student_id: int
    ) -> Tuple[bytes, str, str]:
        """Safely read raw bytes of a student's document for download.

        Returns:
            Tuple of (file_bytes, original_filename, mime_type).
        """
        doc = self.db.get_document(document_id=document_id, student_id=student_id)
        if doc is None:
            raise DocumentAccessError(
                "You do not have permission to access this document."
            )

        student_upload_dir = get_student_upload_dir(self.upload_dir, student_id)
        try:
            raw_bytes = read_safe_file_bytes(
                file_path=Path(doc["file_path"]),
                allowed_root=student_upload_dir,
            )
        except SecurityPathError as exc:
            raise DocumentAccessError(str(exc)) from exc
        except FileNotFoundError as exc:
            raise NotFoundError(
                "The original uploaded file could not be found on disk."
            ) from exc

        mime_type, _ = mimetypes.guess_type(doc["original_filename"])
        return raw_bytes, doc["original_filename"], mime_type or "application/octet-stream"

    def delete_document(self, document_id: int, student_id: int) -> bool:
        """Delete a student's document record and remove its stored local files."""
        doc = self.db.get_document(document_id=document_id, student_id=student_id)
        if doc is None:
            raise DocumentAccessError(
                "Document was not found for the selected student profile."
            )

        deleted = self.db.delete_document(document_id=document_id, student_id=student_id)
        if deleted:
            student_upload_dir = get_student_upload_dir(self.upload_dir, student_id)
            student_extracted_dir = get_student_extracted_dir(
                self.extracted_dir, student_id
            )
            try:
                safe_delete_file(Path(doc["file_path"]), student_upload_dir)
            except SecurityPathError:
                pass
            if doc.get("extracted_path"):
                try:
                    safe_delete_file(Path(doc["extracted_path"]), student_extracted_dir)
                except SecurityPathError:
                    pass
            if self.vector_store is not None:
                try:
                    self.vector_store.delete_document_vectors(student_id, document_id)
                except Exception:
                    pass
            self.db.mark_curriculum_outdated(student_id=student_id, subject=doc["subject"])
        return deleted

    def get_student_stats(self, student_id: int) -> Dict[str, Any]:
        """Return summary counts and per-subject counts for a student's library."""
        return self.db.get_student_document_stats(student_id)

    def reprocess_document(self, document_id: int, student_id: int) -> Dict[str, Any]:
        """Re-run text extraction and local OCR on an already-uploaded student document."""
        doc = self.db.get_document(document_id=document_id, student_id=student_id)
        if doc is None:
            raise DocumentAccessError(
                "Document was not found for the selected student profile."
            )

        student_upload_dir = get_student_upload_dir(self.upload_dir, student_id)
        try:
            raw_bytes = read_safe_file_bytes(
                file_path=Path(doc["file_path"]),
                allowed_root=student_upload_dir,
            )
        except SecurityPathError as exc:
            raise DocumentAccessError(str(exc)) from exc
        except FileNotFoundError as exc:
            raise NotFoundError(
                "The original uploaded file could not be found on disk."
            ) from exc

        extraction = self.processor.process_file(
            file_bytes=raw_bytes, filename=doc["original_filename"]
        )
        if extraction.processing_status == STATUS_FAILED:
            raise DocumentProcessingError(extraction.status_message)

        updated = self.db.update_document_extraction(
            document_id=document_id,
            student_id=student_id,
            processing_status=extraction.processing_status,
            status_message=extraction.status_message,
            requires_ocr=extraction.requires_ocr,
            extracted_text=extraction.extracted_text,
            extracted_pages=extraction.extracted_pages,
            page_count=extraction.page_count,
        )
        if updated is None:
            raise DocumentAccessError("Could not update document extraction state.")

        # Refresh RAG-ready JSON payload & invalidate outdated curriculum cache
        extracted_file = save_extracted_payload(
            payload=self._build_rag_ready_payload(updated),
            document_id=updated["id"],
            base_extracted_dir=self.extracted_dir,
            student_id=student_id,
        )
        self.db.update_document_extracted_path(
            document_id=updated["id"],
            student_id=student_id,
            extracted_path=str(extracted_file),
        )
        updated["extracted_path"] = str(extracted_file)

        if self.vector_store is not None:
            try:
                self.vector_store.delete_document_vectors(student_id, document_id)
            except Exception:
                pass
        self.db.mark_curriculum_outdated(student_id=student_id, subject=updated["subject"])
        return updated

    def load_extracted_json(
        self, document_id: int, student_id: int
    ) -> Optional[Dict[str, Any]]:
        """Read the persisted RAG-ready JSON payload for a student's document."""
        doc = self.db.get_document(document_id=document_id, student_id=student_id)
        if doc is None or not doc.get("extracted_path"):
            return None
        student_extracted_dir = get_student_extracted_dir(
            self.extracted_dir, student_id
        )
        raw = read_safe_file_bytes(
            file_path=Path(doc["extracted_path"]),
            allowed_root=student_extracted_dir,
        )
        return json.loads(raw.decode("utf-8"))
