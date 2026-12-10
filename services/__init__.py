"""Business logic services for EduMind AI (Phase 1 & Phase 2)."""

from services.chunking_service import ChunkingService
from services.curriculum_service import CurriculumConsentError, CurriculumService
from services.document_processor import DocumentProcessor, ExtractionResult
from services.document_service import (
    DocumentAccessError,
    DocumentProcessingError,
    DocumentService,
    DocumentValidationError,
    DuplicateDocumentError,
)
from services.embedding_service import EmbeddingService, EmbeddingServiceError
from services.indexing_service import IndexingService
from services.ocr_service import OCRService
from services.llm_service import (
    GroqLLMService,
    LLMAuthenticationError,
    LLMCallResult,
    LLMConfigurationError,
    LLMInvalidResponseError,
    LLMModelNotFoundError,
    LLMRateLimitError,
    LLMServiceError,
)
from services.retrieval_service import RetrievalService
from services.student_service import (
    NotFoundError,
    ServiceError,
    StudentService,
    ValidationError,
)
from services.vector_store_service import VectorStoreError, VectorStoreService

__all__ = [
    "ChunkingService",
    "CurriculumConsentError",
    "CurriculumService",
    "DocumentAccessError",
    "DocumentProcessingError",
    "DocumentProcessor",
    "DocumentService",
    "DocumentValidationError",
    "DuplicateDocumentError",
    "EmbeddingService",
    "EmbeddingServiceError",
    "ExtractionResult",
    "GroqLLMService",
    "IndexingService",
    "LLMAuthenticationError",
    "LLMCallResult",
    "LLMConfigurationError",
    "LLMInvalidResponseError",
    "LLMModelNotFoundError",
    "LLMRateLimitError",
    "LLMServiceError",
    "NotFoundError",
    "OCRService",
    "RetrievalService",
    "ServiceError",
    "StudentService",
    "ValidationError",
    "VectorStoreError",
    "VectorStoreService",
]
