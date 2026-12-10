"""Business logic services for EduMind AI."""

from services.document_processor import DocumentProcessor, ExtractionResult
from services.document_service import (
    DocumentAccessError,
    DocumentProcessingError,
    DocumentService,
    DocumentValidationError,
    DuplicateDocumentError,
)
from services.student_service import (
    NotFoundError,
    ServiceError,
    StudentService,
    ValidationError,
)

__all__ = [
    "DocumentAccessError",
    "DocumentProcessingError",
    "DocumentProcessor",
    "DocumentService",
    "DocumentValidationError",
    "DuplicateDocumentError",
    "ExtractionResult",
    "NotFoundError",
    "ServiceError",
    "StudentService",
    "ValidationError",
]
