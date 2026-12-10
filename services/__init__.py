"""Business logic services for EduMind AI (Phase 1 & Phase 2)."""

from services.answer_evaluator import AnswerEvaluator
from services.assessment_service import AssessmentService, DuplicateSubmissionError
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
from services.graph_service import GraphService
from services.indexing_service import IndexingService
from services.learning_evidence_service import LearningEvidenceService
from services.lesson_service import LessonService
from services.llm_providers import (
    BaseLLMProvider,
    GroqProvider,
    OpenAIProvider,
    RawLLMOutput,
)
from services.llm_service import (
    GroqLLMService,
    LLMAuthenticationError,
    LLMCallResult,
    LLMConfigurationError,
    LLMInvalidResponseError,
    LLMModelNotFoundError,
    LLMRateLimitError,
    LLMService,
    LLMServiceError,
    LLMSpendLimitExceededError,
)
from services.mastery_service import MasteryService
from services.math_evaluator import MathCheckResult, MathEvaluator
from services.mistake_analysis_service import MistakeAnalysisService
from services.ocr_service import OCRService
from services.question_generator import QuestionGenerator
from services.question_validator import QuestionValidator
from services.recommendation_service import RecommendationService
from services.retrieval_service import RetrievalService
from services.session_memory_service import SessionMemoryService
from services.student_service import (
    NotFoundError,
    ServiceError,
    StudentService,
    ValidationError,
)
from services.teaching_strategy_service import TeachingStrategyService
from services.tutor_orchestrator import TutorOrchestrator
from services.tutor_service import TutorService
from services.vector_store_service import VectorStoreError, VectorStoreService
from services.visualization_service import VisualizationService

__all__ = [
    "AnswerEvaluator",
    "AssessmentService",
    "BaseLLMProvider",
    "ChunkingService",
    "CurriculumConsentError",
    "CurriculumService",
    "DocumentAccessError",
    "DocumentProcessingError",
    "DocumentProcessor",
    "DocumentService",
    "DocumentValidationError",
    "DuplicateDocumentError",
    "DuplicateSubmissionError",
    "EmbeddingService",
    "EmbeddingServiceError",
    "ExtractionResult",
    "GraphService",
    "GroqLLMService",
    "GroqProvider",
    "IndexingService",
    "LearningEvidenceService",
    "LessonService",
    "LLMAuthenticationError",
    "LLMCallResult",
    "LLMConfigurationError",
    "LLMInvalidResponseError",
    "LLMModelNotFoundError",
    "LLMRateLimitError",
    "LLMService",
    "LLMServiceError",
    "LLMSpendLimitExceededError",
    "MasteryService",
    "MathCheckResult",
    "MathEvaluator",
    "MistakeAnalysisService",
    "NotFoundError",
    "OCRService",
    "OpenAIProvider",
    "QuestionGenerator",
    "QuestionValidator",
    "RawLLMOutput",
    "RecommendationService",
    "RetrievalService",
    "ServiceError",
    "SessionMemoryService",
    "StudentService",
    "TeachingStrategyService",
    "TutorOrchestrator",
    "TutorService",
    "ValidationError",
    "VectorStoreError",
    "VectorStoreService",
    "VisualizationService",
]
