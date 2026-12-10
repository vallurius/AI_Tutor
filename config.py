"""Application configuration and domain constants for EduMind AI (Phase 1 & Phase 2)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Set, Tuple

from dotenv import load_dotenv

BASE_DIR: Path = Path(__file__).resolve().parent

# Load environment variables from .env if present
load_dotenv(dotenv_path=BASE_DIR / ".env")


def _resolve_storage_path(env_var: str, default_relative: str) -> Path:
    """Resolve a storage path from environment variable relative to BASE_DIR."""
    raw = os.getenv(env_var, default_relative).strip()
    path = Path(raw)
    if not path.is_absolute():
        path = BASE_DIR / path
    return path.resolve()


APP_NAME: str = os.getenv("APP_NAME", "EduMind AI")
APP_TAGLINE: str = "Adaptive Learning Tutor • RAG Curriculum Intelligence"
APP_ENV: str = os.getenv("APP_ENV", "development")

STORAGE_DIR: Path = (BASE_DIR / "storage").resolve()
DATABASE_PATH: Path = _resolve_storage_path("DATABASE_PATH", "storage/edumind.db")
UPLOAD_DIR: Path = _resolve_storage_path("UPLOAD_DIR", "storage/uploads")
EXTRACTED_DIR: Path = _resolve_storage_path("EXTRACTED_DIR", "storage/extracted")
VECTOR_DB_PATH: Path = _resolve_storage_path("VECTOR_DB_PATH", "storage/vector_db")
ASSETS_DIR: Path = (BASE_DIR / "assets").resolve()

MAX_UPLOAD_SIZE_MB: int = int(os.getenv("MAX_UPLOAD_SIZE_MB", "25"))
MAX_UPLOAD_SIZE_BYTES: int = MAX_UPLOAD_SIZE_MB * 1024 * 1024

# ------------------------------------------------------------------
# Phase 2 & Multi-Provider LLM Settings (Groq + OpenAI)
# ------------------------------------------------------------------
DEFAULT_LLM_PROVIDER: str = "groq"
SUPPORTED_LLM_PROVIDERS: Tuple[str, ...] = ("groq", "openai")

DEFAULT_GROQ_MODEL: str = "openai/gpt-oss-120b"
DEFAULT_OPENAI_MODEL: str = "gpt-5.4-mini"

GROQ_MODEL: str = os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL).strip() or DEFAULT_GROQ_MODEL
OPENAI_MODEL: str = os.getenv("OPENAI_MODEL", DEFAULT_OPENAI_MODEL).strip() or DEFAULT_OPENAI_MODEL

GROQ_TEMPERATURE: float = float(os.getenv("GROQ_TEMPERATURE", "0.1"))
GROQ_TIMEOUT_SECONDS: int = int(os.getenv("GROQ_TIMEOUT_SECONDS", "45"))
GROQ_MAX_RETRIES: int = int(os.getenv("GROQ_MAX_RETRIES", "3"))
GROQ_MAX_REQUESTS_PER_ANALYSIS: int = int(
    os.getenv("GROQ_MAX_REQUESTS_PER_ANALYSIS", "20")
)
GROQ_MAX_INPUT_CHARS_PER_BATCH: int = int(
    os.getenv("GROQ_MAX_INPUT_CHARS_PER_BATCH", "6500")
)

LLM_MAX_OUTPUT_TOKENS: int = max(256, int(os.getenv("LLM_MAX_OUTPUT_TOKENS", "4096")))
LLM_DAILY_SPEND_LIMIT_USD: float = max(
    0.0, float(os.getenv("LLM_DAILY_SPEND_LIMIT_USD", "0.50"))
)

# Estimated token pricing in USD per 1,000,000 tokens: (input_rate, output_rate)
LLM_PRICING_PER_1M_TOKENS: Dict[str, Tuple[float, float]] = {
    # OpenAI models
    "gpt-5.4-mini": (0.40, 1.60),
    "gpt-5-mini": (0.25, 2.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1-nano": (0.10, 0.40),
    # Groq-hosted models
    "openai/gpt-oss-120b": (0.15, 0.60),
    "openai/gpt-oss-20b": (0.075, 0.30),
    "qwen/qwen3.8-27b": (0.20, 0.60),
    "allam-2-7b": (0.05, 0.08),
}
_DEFAULT_PROVIDER_PRICING: Dict[str, Tuple[float, float]] = {
    "openai": (0.40, 1.60),
    "groq": (0.15, 0.60),
}


def estimate_llm_cost_usd(
    provider: str,
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
) -> float:
    """Estimate USD cost from token counts using configured per-1M-token rates."""
    model_key = (model or "").strip().lower()
    prov_key = (provider or "groq").strip().lower()
    in_rate, out_rate = LLM_PRICING_PER_1M_TOKENS.get(
        model_key,
        _DEFAULT_PROVIDER_PRICING.get(prov_key, (0.25, 1.00)),
    )
    cost = (max(0, int(prompt_tokens)) / 1_000_000.0) * in_rate + (
        max(0, int(completion_tokens)) / 1_000_000.0
    ) * out_rate
    return round(cost, 6)

EMBEDDING_MODEL: str = os.getenv(
    "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
).strip()
EMBEDDING_BATCH_SIZE: int = int(os.getenv("EMBEDDING_BATCH_SIZE", "32"))

CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "150"))

INDEXING_VERSION: str = os.getenv("INDEXING_VERSION", "1.0").strip()
CURRICULUM_ANALYSIS_VERSION: str = os.getenv(
    "CURRICULUM_ANALYSIS_VERSION", "1.0"
).strip()

# ------------------------------------------------------------------
# Phase 3: Diagnostic Assessment, Question Generation & Mastery
# ------------------------------------------------------------------
QUESTION_BATCH_SIZE: int = max(1, int(os.getenv("QUESTION_BATCH_SIZE", "3")))
NUMERICAL_TOLERANCE: float = float(os.getenv("NUMERICAL_TOLERANCE", "0.001"))
MASTERY_MIN_QUESTIONS: int = max(1, int(os.getenv("MASTERY_MIN_QUESTIONS", "3")))

ASSESSMENT_QUESTION_COUNTS: List[int] = [10, 15, 20, 30]
ASSESSMENT_MODES: List[str] = ["Diagnostic Assessment", "Practice Quiz"]
ASSESSMENT_DIFFICULTY_OPTIONS: List[str] = [
    "Automatically selected",
    "Beginner",
    "Intermediate",
    "Advanced",
]

QUESTION_TYPES: List[str] = [
    "multiple_choice",
    "true_false",
    "fill_in_the_blank",
    "numerical",
    "short_answer",
    "mathematical_expression",
    "graph_based",
]

QUESTION_TYPE_LABELS: Dict[str, str] = {
    "multiple_choice": "Multiple Choice",
    "true_false": "True or False",
    "fill_in_the_blank": "Fill in the Blank",
    "numerical": "Numerical Answer",
    "short_answer": "Short Answer",
    "mathematical_expression": "Mathematical Expression",
    "graph_based": "Graph-Based Question",
}

QUESTION_FORMAT_PRESETS: Dict[str, List[str]] = {
    "Mixed (Recommended)": [
        "multiple_choice",
        "true_false",
        "fill_in_the_blank",
        "numerical",
        "mathematical_expression",
        "short_answer",
        "graph_based",
    ],
    "All Multiple Choice (Exam Prep)": ["multiple_choice"],
    "Math & Visual Focus": [
        "numerical",
        "mathematical_expression",
        "graph_based",
        "multiple_choice",
    ],
    "Short Answer & Conceptual": ["short_answer", "fill_in_the_blank", "true_false"],
    "True or False Only": ["true_false"],
    "Numerical & Expressions Only": ["numerical", "mathematical_expression"],
    "Graph-Based Focus": ["graph_based", "multiple_choice"],
}

ASSESSMENT_STATUS_IN_PROGRESS: str = "in_progress"
ASSESSMENT_STATUS_PAUSED: str = "paused"
ASSESSMENT_STATUS_COMPLETED: str = "completed"

MASTERY_STRONG: str = "Strong Understanding"
MASTERY_DEVELOPING: str = "Developing"
MASTERY_NEEDS_PRACTICE: str = "Needs Practice"
MASTERY_NEEDS_FOUNDATION: str = "Needs Foundation"
MASTERY_NOT_ENOUGH_EVIDENCE: str = "Not Enough Evidence"
MASTERY_NOT_ASSESSED: str = "Not Assessed"

MISTAKE_CATEGORIES: List[str] = [
    "Conceptual misunderstanding",
    "Calculation error",
    "Formula application error",
    "Sign error",
    "Incorrect interpretation",
    "Missing prerequisite knowledge",
    "Graph interpretation error",
    "Insufficient evidence to classify",
]

# ------------------------------------------------------------------
# Phase 4: Interactive AI Tutor, Strategies & Visual Explanations
# ------------------------------------------------------------------
TUTOR_STATE_TOPIC_SELECTED: str = "TOPIC_SELECTED"
TUTOR_STATE_EXPLAINING_CONCEPT: str = "EXPLAINING_CONCEPT"
TUTOR_STATE_SHOWING_EXAMPLE: str = "SHOWING_EXAMPLE"
TUTOR_STATE_CHECKING_UNDERSTANDING: str = "CHECKING_UNDERSTANDING"
TUTOR_STATE_WAITING_FOR_ANSWER: str = "WAITING_FOR_ANSWER"
TUTOR_STATE_EVALUATING_ANSWER: str = "EVALUATING_ANSWER"
TUTOR_STATE_PROVIDING_HINT: str = "PROVIDING_HINT"
TUTOR_STATE_RETEACHING: str = "RETEACHING"
TUTOR_STATE_INDEPENDENT_PRACTICE: str = "INDEPENDENT_PRACTICE"
TUTOR_STATE_LESSON_COMPLETED: str = "LESSON_COMPLETED"
TUTOR_STATE_SESSION_PAUSED: str = "SESSION_PAUSED"

TUTOR_STATES: List[str] = [
    TUTOR_STATE_TOPIC_SELECTED,
    TUTOR_STATE_EXPLAINING_CONCEPT,
    TUTOR_STATE_SHOWING_EXAMPLE,
    TUTOR_STATE_CHECKING_UNDERSTANDING,
    TUTOR_STATE_WAITING_FOR_ANSWER,
    TUTOR_STATE_EVALUATING_ANSWER,
    TUTOR_STATE_PROVIDING_HINT,
    TUTOR_STATE_RETEACHING,
    TUTOR_STATE_INDEPENDENT_PRACTICE,
    TUTOR_STATE_LESSON_COMPLETED,
    TUTOR_STATE_SESSION_PAUSED,
]

TUTOR_SESSION_STATUS_ACTIVE: str = "active"
TUTOR_SESSION_STATUS_PAUSED: str = "paused"
TUTOR_SESSION_STATUS_ON_BREAK: str = "on_break"
TUTOR_SESSION_STATUS_COMPLETED: str = "completed"

TEACHING_STRATEGIES: List[str] = [
    "Step-by-step explanation",
    "Visual explanation",
    "Real-world example",
    "Analogy",
    "Worked example",
    "Guided problem-solving",
    "Simplified explanation",
    "Practice-based learning",
]

TUTOR_RESPONSE_TYPES: List[str] = [
    "concept_explanation",
    "worked_example",
    "hint",
    "visual_explanation",
    "practice_question",
    "answer_feedback",
    "misconception_correction",
    "lesson_summary",
    "off_topic_redirect",
]

VISUALIZATION_TYPES: List[str] = [
    "linear",
    "quadratic",
    "absolute_value",
    "inequality",
    "function",
    "coordinate_points",
    "number_line",
    "fractions",
    "geometry",
    "transformation",
    "angles",
    "bar_graph",
    "scatter_plot",
]

CHROMA_COLLECTION_NAME: str = "edumind_study_materials"


def _get_config_value(name: str, default: str = "") -> str:
    """Read a config value fresh from local .env, environment variables, or Streamlit secrets."""
    env_file = BASE_DIR / ".env"
    if env_file.exists():
        load_dotenv(dotenv_path=env_file, override=True)
    val = os.getenv(name)
    if val is not None and str(val).strip() != "":
        return str(val).strip()

    # Fallback to Streamlit Community Cloud st.secrets (top-level or 1-level nested [section], case-insensitive)
    try:
        import streamlit as st

        target_lower = name.lower()
        for k, secret_val in st.secrets.items():
            if str(k).lower() == target_lower and secret_val is not None and not hasattr(secret_val, "items"):
                cleaned = str(secret_val).strip().strip('"').strip("'")
                if cleaned != "":
                    return cleaned
        for _, section in st.secrets.items():
            if hasattr(section, "items"):
                for k, secret_val in section.items():
                    if str(k).lower() == target_lower and secret_val is not None and not hasattr(secret_val, "items"):
                        cleaned = str(secret_val).strip().strip('"').strip("'")
                        if cleaned != "":
                            return cleaned
    except Exception:
        pass

    return default


def get_groq_api_key() -> str:
    """Read GROQ_API_KEY fresh from environment or Streamlit secrets without exposing it."""
    key = _get_config_value("GROQ_API_KEY", "")
    if key.lower() in ("", "your_groq_api_key_here", "your-api-key", "changeme"):
        return ""
    return key


def get_groq_model() -> str:
    """Read GROQ_MODEL fresh from environment with a valid current default."""
    return _get_config_value("GROQ_MODEL", DEFAULT_GROQ_MODEL) or DEFAULT_GROQ_MODEL


def is_groq_configured() -> bool:
    """Return True if a non-placeholder GROQ_API_KEY is configured."""
    return bool(get_groq_api_key())


def get_openai_api_key() -> str:
    """Read OPENAI_API_KEY fresh from environment or Streamlit secrets without exposing it."""
    key = _get_config_value("OPENAI_API_KEY", "")
    if key.lower() in ("", "your_openai_api_key_here", "your-api-key", "changeme"):
        return ""
    return key


def get_openai_model() -> str:
    """Read OPENAI_MODEL fresh from environment (defaults to gpt-5.4-mini)."""
    return _get_config_value("OPENAI_MODEL", DEFAULT_OPENAI_MODEL) or DEFAULT_OPENAI_MODEL


def get_openai_reasoning_effort() -> str:
    """Read OPENAI_REASONING_EFFORT for GPT-5 / o-series reasoning models (defaults to 'low')."""
    raw = _get_config_value("OPENAI_REASONING_EFFORT", "low").lower()
    if raw in ("minimal", "low", "medium", "high"):
        return raw
    return "low"


def is_openai_configured() -> bool:
    """Return True if a non-placeholder OPENAI_API_KEY is configured."""
    return bool(get_openai_api_key())


def get_llm_provider() -> str:
    """Return active primary LLM provider ('groq' or 'openai'), defaulting to Groq when configured."""
    raw = _get_config_value("LLM_PROVIDER", DEFAULT_LLM_PROVIDER).lower()
    if raw in SUPPORTED_LLM_PROVIDERS:
        return raw
    return DEFAULT_LLM_PROVIDER


def is_openai_fallback_enabled() -> bool:
    """Return True only when Groq -> OpenAI rate-limit fallback is explicitly enabled."""
    raw = _get_config_value("LLM_ENABLE_OPENAI_FALLBACK", "false").lower()
    return raw in ("1", "true", "yes", "on")


def get_llm_max_output_tokens() -> int:
    """Read configurable max output token limit from environment."""
    try:
        val = int(_get_config_value("LLM_MAX_OUTPUT_TOKENS", str(LLM_MAX_OUTPUT_TOKENS)))
        return max(128, val)
    except ValueError:
        return LLM_MAX_OUTPUT_TOKENS


def get_llm_daily_spend_limit_usd() -> float:
    """Read configurable daily spending limit in USD from environment."""
    try:
        val = float(
            _get_config_value("LLM_DAILY_SPEND_LIMIT_USD", str(LLM_DAILY_SPEND_LIMIT_USD))
        )
        return max(0.0, val)
    except ValueError:
        return LLM_DAILY_SPEND_LIMIT_USD


def is_any_llm_configured() -> bool:
    """Return True if at least one supported LLM provider (Groq or OpenAI) is configured."""
    return is_groq_configured() or is_openai_configured()


# ------------------------------------------------------------------
# Domain Constants (Phase 1 & Phase 2)
# ------------------------------------------------------------------
GRADE_LEVELS: List[str] = [f"Grade {i}" for i in range(1, 13)]

DEFAULT_SUBJECTS: List[str] = [
    "Mathematics",
    "Science",
    "English Language Arts",
    "Social Studies",
    "Physics",
    "Chemistry",
    "Biology",
    "History",
    "Geography",
    "Computer Science",
    "Foreign Language",
    "Economics",
    "Art & Design",
]

CURRICULUM_SUGGESTIONS: List[str] = [
    "",
    "Common Core",
    "AP (Advanced Placement)",
    "IB (International Baccalaureate)",
    "CBSE",
    "ICSE",
    "GCSE / IGCSE",
    "State Standards",
    "Honors",
    "Other / Custom",
]

LEARNING_PREFERENCES: List[str] = [
    "Visual explanations",
    "Step-by-step explanations",
    "Real-world examples",
    "Practice-based learning",
]

LEARNING_PREFERENCE_DESCRIPTIONS: Dict[str, str] = {
    "Visual explanations": "Diagrams, charts, mind maps, and structured layouts",
    "Step-by-step explanations": "Guided breakdowns from foundational steps to full solutions",
    "Real-world examples": "Everyday analogies and practical applications of concepts",
    "Practice-based learning": "Worked problems, exercises, and active recall drills",
}

DIFFICULTY_LEVELS: List[str] = [
    "Beginner",
    "Intermediate",
    "Advanced",
    "Automatically adaptive",
]

TOPIC_DIFFICULTY_LEVELS: List[str] = ["Beginner", "Intermediate", "Advanced"]

MATERIAL_TYPES: List[str] = [
    "Textbook",
    "Class notes",
    "Study guide",
    "Worksheet",
    "Practice exam",
    "Answer key",
    "Formula sheet",
    "Other",
]

# Supported file types
TEXT_DOCUMENT_EXTENSIONS: Set[str] = {".pdf", ".docx", ".txt"}
IMAGE_EXTENSIONS: Set[str] = {".png", ".jpg", ".jpeg"}
SUPPORTED_EXTENSIONS: Set[str] = TEXT_DOCUMENT_EXTENSIONS | IMAGE_EXTENSIONS
SUPPORTED_UPLOAD_TYPES: List[str] = ["pdf", "docx", "txt", "png", "jpg", "jpeg"]

# Phase 1 Document Processing statuses
STATUS_PROCESSED: str = "processed"
STATUS_PENDING_OCR: str = "pending_ocr"
STATUS_PENDING: str = "pending"
STATUS_FAILED: str = "failed"

STATUS_LABELS: Dict[str, str] = {
    STATUS_PROCESSED: "Processed",
    STATUS_PENDING_OCR: "Pending OCR",
    STATUS_PENDING: "Pending",
    STATUS_FAILED: "Needs Attention",
}

# Phase 2 Vector Indexing statuses
INDEX_STATUS_NOT_INDEXED: str = "not_indexed"
INDEX_STATUS_INDEXING: str = "indexing"
INDEX_STATUS_INDEXED: str = "indexed"
INDEX_STATUS_PENDING_OCR: str = "pending_ocr"
INDEX_STATUS_FAILED: str = "failed"

INDEX_STATUS_LABELS: Dict[str, str] = {
    INDEX_STATUS_NOT_INDEXED: "Not Indexed",
    INDEX_STATUS_INDEXING: "Indexing",
    INDEX_STATUS_INDEXED: "Indexed",
    INDEX_STATUS_PENDING_OCR: "Pending OCR",
    INDEX_STATUS_FAILED: "Index Error",
}

# Phase 2 Curriculum Analysis statuses
CURRICULUM_STATUS_NOT_GENERATED: str = "not_generated"
CURRICULUM_STATUS_IN_PROGRESS: str = "in_progress"
CURRICULUM_STATUS_READY: str = "ready"
CURRICULUM_STATUS_OUTDATED: str = "outdated"
CURRICULUM_STATUS_INSUFFICIENT: str = "insufficient_materials"
CURRICULUM_STATUS_FAILED: str = "failed"

CURRICULUM_STATUS_LABELS: Dict[str, str] = {
    CURRICULUM_STATUS_NOT_GENERATED: "Not Analyzed",
    CURRICULUM_STATUS_IN_PROGRESS: "Analyzing",
    CURRICULUM_STATUS_READY: "Ready",
    CURRICULUM_STATUS_OUTDATED: "Update Recommended",
    CURRICULUM_STATUS_INSUFFICIENT: "Insufficient Materials",
    CURRICULUM_STATUS_FAILED: "Analysis Failed",
}

# Heuristic threshold for detecting scanned PDFs
SCANNED_PDF_MIN_CHARS_PER_PAGE: int = 20
SCANNED_PDF_MIN_TOTAL_CHARS: int = 30

# Preview length limits
DEFAULT_PREVIEW_CHAR_LIMIT: int = 1200

# Study duration bounds (minutes)
MIN_DAILY_STUDY_MINUTES: int = 15
MAX_DAILY_STUDY_MINUTES: int = 240
DEFAULT_DAILY_STUDY_MINUTES: int = 45

MIN_BREAK_MINUTES: int = 5
MAX_BREAK_MINUTES: int = 60
DEFAULT_BREAK_MINUTES: int = 10

# Coming Soon roadmap items (Phase 5+ features; Curriculum Analysis, Diagnostics & AI Tutor are live)
COMING_SOON_FEATURES: List[Dict[str, str]] = [
    {
        "title": "Adaptive Mastery Engine",
        "icon": "⚡",
        "phase": "Phase 5",
        "description": "Continuous long-term mastery tracking and spaced-repetition reviews across every unit.",
    },
    {
        "title": "Exam Preparation Planner",
        "icon": "📝",
        "phase": "Phase 5",
        "description": "Targeted exam countdown schedules, timed mock exams, and personalized formula sheet drills.",
    },
    {
        "title": "Parent Progress Analytics",
        "icon": "📈",
        "phase": "Phase 5",
        "description": "Long-term mastery trends, weekly study streaks, and parent-friendly progress reports.",
    },
]


def ensure_directories(
    db_path: Path = DATABASE_PATH,
    upload_dir: Path = UPLOAD_DIR,
    extracted_dir: Path = EXTRACTED_DIR,
    vector_db_path: Path = VECTOR_DB_PATH,
) -> None:
    """Create required local storage directories if they do not exist."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    upload_dir.mkdir(parents=True, exist_ok=True)
    extracted_dir.mkdir(parents=True, exist_ok=True)
    vector_db_path.mkdir(parents=True, exist_ok=True)
