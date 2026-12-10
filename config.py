"""Application configuration and domain constants for EduMind AI."""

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
APP_TAGLINE: str = "Adaptive Learning Tutor • Personalized Curriculum Workspace"
APP_ENV: str = os.getenv("APP_ENV", "development")

STORAGE_DIR: Path = (BASE_DIR / "storage").resolve()
DATABASE_PATH: Path = _resolve_storage_path("DATABASE_PATH", "storage/edumind.db")
UPLOAD_DIR: Path = _resolve_storage_path("UPLOAD_DIR", "storage/uploads")
EXTRACTED_DIR: Path = _resolve_storage_path("EXTRACTED_DIR", "storage/extracted")
ASSETS_DIR: Path = (BASE_DIR / "assets").resolve()

MAX_UPLOAD_SIZE_MB: int = int(os.getenv("MAX_UPLOAD_SIZE_MB", "25"))
MAX_UPLOAD_SIZE_BYTES: int = MAX_UPLOAD_SIZE_MB * 1024 * 1024

# Domain constants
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

# Processing statuses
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

# Heuristic threshold for detecting scanned PDFs (minimum extracted non-whitespace chars)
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

# Coming Soon roadmap items displayed on Student Dashboard
COMING_SOON_FEATURES: List[Dict[str, str]] = [
    {
        "title": "AI Curriculum Analysis",
        "icon": "🗺️",
        "phase": "Phase 2",
        "description": "Automatically map uploaded materials into units, key concepts, and prerequisite trees.",
    },
    {
        "title": "Diagnostic Assessment",
        "icon": "🧭",
        "phase": "Phase 2",
        "description": "Identify strengths and knowledge gaps across each subject before starting a study plan.",
    },
    {
        "title": "AI Tutor",
        "icon": "🎓",
        "phase": "Phase 3",
        "description": "Curriculum-grounded explanations tailored to the student's preferred learning style.",
    },
    {
        "title": "Adaptive Practice",
        "icon": "⚡",
        "phase": "Phase 3",
        "description": "Dynamic problem sets that adjust difficulty in real time based on mastery.",
    },
    {
        "title": "Exam Preparation",
        "icon": "📝",
        "phase": "Phase 4",
        "description": "Targeted revision schedules, timed mock quizzes, and formula sheet reviews.",
    },
    {
        "title": "Progress Tracking",
        "icon": "📈",
        "phase": "Phase 4",
        "description": "Visual mastery analytics, study streaks, and parent-friendly progress summaries.",
    },
]

# Future phase config placeholders (unused in Phase 1 — all processing is strictly local)
FUTURE_CONFIG_PLACEHOLDERS: Tuple[str, ...] = (
    "GROQ_API_KEY",
    "EMBEDDING_MODEL",
    "VECTOR_DB_PATH",
)


def ensure_directories(
    db_path: Path = DATABASE_PATH,
    upload_dir: Path = UPLOAD_DIR,
    extracted_dir: Path = EXTRACTED_DIR,
) -> None:
    """Create required local storage directories if they do not exist."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    upload_dir.mkdir(parents=True, exist_ok=True)
    extracted_dir.mkdir(parents=True, exist_ok=True)
