"""Input and document validation rules for EduMind AI."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Sequence

from config import (
    DIFFICULTY_LEVELS,
    GRADE_LEVELS,
    LEARNING_PREFERENCES,
    MATERIAL_TYPES,
    MAX_BREAK_MINUTES,
    MAX_DAILY_STUDY_MINUTES,
    MAX_UPLOAD_SIZE_BYTES,
    MAX_UPLOAD_SIZE_MB,
    MIN_BREAK_MINUTES,
    MIN_DAILY_STUDY_MINUTES,
    SUPPORTED_EXTENSIONS,
)


@dataclass
class ValidationResult:
    """Represents the outcome of validating user input or a file."""

    is_valid: bool
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    @property
    def error_message(self) -> str:
        return " ".join(self.errors)


def normalize_subjects(subjects: Sequence[str]) -> List[str]:
    """Trim whitespace and remove duplicates while preserving order."""
    seen = set()
    cleaned: List[str] = []
    for raw in subjects:
        item = " ".join(str(raw).strip().split())
        if not item:
            continue
        key = item.lower()
        if key not in seen:
            seen.add(key)
            cleaned.append(item)
    return cleaned


def validate_student_basic_info(
    name: str,
    grade_level: str,
    school_name: str = "",
    curriculum: str = "",
) -> ValidationResult:
    """Validate core student identity fields (Step 1 of onboarding)."""
    errors: List[str] = []
    cleaned_name = " ".join((name or "").strip().split())

    if not cleaned_name:
        errors.append("Please enter the student's name.")
    elif len(cleaned_name) < 2:
        errors.append("Student name must be at least 2 characters long.")
    elif len(cleaned_name) > 80:
        errors.append("Student name must be 80 characters or fewer.")

    if grade_level not in GRADE_LEVELS:
        errors.append("Please select a valid grade level (Grade 1–12).")

    if school_name and len(school_name.strip()) > 120:
        errors.append("School name must be 120 characters or fewer.")

    if curriculum and len(curriculum.strip()) > 120:
        errors.append("Curriculum or syllabus must be 120 characters or fewer.")

    return ValidationResult(is_valid=len(errors) == 0, errors=errors)


def validate_student_learning_config(
    subjects: Sequence[str],
    learning_preferences: Sequence[str],
    difficulty_level: str,
    daily_study_duration: int,
    preferred_break_duration: int,
    learning_goals: str = "",
) -> ValidationResult:
    """Validate subjects and learning preferences (Step 2 of onboarding)."""
    errors: List[str] = []
    cleaned_subjects = normalize_subjects(subjects)

    if not cleaned_subjects:
        errors.append("Please select or add at least one subject.")
    else:
        for subj in cleaned_subjects:
            if len(subj) > 60:
                errors.append(f"Subject '{subj[:25]}...' must be 60 characters or fewer.")

    valid_prefs = [p for p in learning_preferences if p in LEARNING_PREFERENCES]
    if not valid_prefs:
        errors.append("Please choose at least one learning preference.")
    elif len(valid_prefs) != len(learning_preferences):
        errors.append("One or more selected learning preferences are invalid.")

    if difficulty_level not in DIFFICULTY_LEVELS:
        errors.append("Please select a valid preferred difficulty level.")

    if (
        not isinstance(daily_study_duration, int)
        or daily_study_duration < MIN_DAILY_STUDY_MINUTES
        or daily_study_duration > MAX_DAILY_STUDY_MINUTES
    ):
        errors.append(
            f"Daily study duration must be between {MIN_DAILY_STUDY_MINUTES} "
            f"and {MAX_DAILY_STUDY_MINUTES} minutes."
        )

    if (
        not isinstance(preferred_break_duration, int)
        or preferred_break_duration < MIN_BREAK_MINUTES
        or preferred_break_duration > MAX_BREAK_MINUTES
    ):
        errors.append(
            f"Preferred study break duration must be between {MIN_BREAK_MINUTES} "
            f"and {MAX_BREAK_MINUTES} minutes."
        )

    if learning_goals and len(learning_goals.strip()) > 1000:
        errors.append("Learning goals must be 1,000 characters or fewer.")

    return ValidationResult(is_valid=len(errors) == 0, errors=errors)


def validate_student_profile(
    name: str,
    grade_level: str,
    subjects: Sequence[str],
    learning_preferences: Sequence[str],
    difficulty_level: str,
    daily_study_duration: int,
    preferred_break_duration: int,
    school_name: str = "",
    curriculum: str = "",
    learning_goals: str = "",
) -> ValidationResult:
    """Validate all fields of a complete student profile."""
    basic = validate_student_basic_info(
        name=name,
        grade_level=grade_level,
        school_name=school_name,
        curriculum=curriculum,
    )
    learning = validate_student_learning_config(
        subjects=subjects,
        learning_preferences=learning_preferences,
        difficulty_level=difficulty_level,
        daily_study_duration=daily_study_duration,
        preferred_break_duration=preferred_break_duration,
        learning_goals=learning_goals,
    )
    all_errors = basic.errors + learning.errors
    return ValidationResult(is_valid=len(all_errors) == 0, errors=all_errors)


def _check_magic_bytes(extension: str, data: bytes) -> bool:
    """Verify that file header signatures match the declared file extension."""
    if extension == ".pdf":
        # Allow minor leading whitespace or BOM before %PDF-
        head = data[:1024].lstrip(b"\xef\xbb\xbf \t\r\n")
        return head.startswith(b"%PDF-")

    if extension == ".docx":
        # DOCX is an OpenXML ZIP container
        return data[:4] in (b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08")

    if extension == ".png":
        return data.startswith(b"\x89PNG\r\n\x1a\n")

    if extension in (".jpg", ".jpeg"):
        return data.startswith(b"\xff\xd8\xff")

    if extension == ".txt":
        # Reject obvious binary blobs disguised with a .txt extension
        sample = data[:4096]
        return b"\x00" not in sample

    return False


def validate_uploaded_file(
    filename: str,
    file_bytes: bytes,
    max_size_bytes: int = MAX_UPLOAD_SIZE_BYTES,
) -> ValidationResult:
    """Validate uploaded file name, extension, size, and header signature."""
    errors: List[str] = []

    if not filename or not filename.strip():
        return ValidationResult(is_valid=False, errors=["File name cannot be empty."])

    extension = Path(filename.strip()).suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        supported_list = ", ".join(sorted(ext.lstrip(".").upper() for ext in SUPPORTED_EXTENSIONS))
        errors.append(
            f"Unsupported file format '{extension or 'unknown'}'. "
            f"Supported formats: {supported_list}."
        )
        return ValidationResult(is_valid=False, errors=errors)

    if not file_bytes:
        errors.append("The uploaded file is empty.")
        return ValidationResult(is_valid=False, errors=errors)

    if len(file_bytes) > max_size_bytes:
        max_mb = max_size_bytes / (1024 * 1024)
        display_mb = int(max_mb) if max_mb.is_integer() else round(max_mb, 1)
        errors.append(
            f"File exceeds the maximum allowed size of {display_mb or MAX_UPLOAD_SIZE_MB} MB."
        )
        return ValidationResult(is_valid=False, errors=errors)

    if not _check_magic_bytes(extension, file_bytes):
        errors.append(
            f"The file '{Path(filename).name}' appears corrupted or does not match "
            f"its {extension.lstrip('.').upper()} format."
        )

    return ValidationResult(is_valid=len(errors) == 0, errors=errors)


def validate_document_metadata(
    subject: str,
    material_type: str,
    unit_chapter: str = "",
    description: str = "",
) -> ValidationResult:
    """Validate user-provided metadata for a study material document."""
    errors: List[str] = []
    cleaned_subject = " ".join((subject or "").strip().split())

    if not cleaned_subject:
        errors.append("Please specify a subject for this study material.")
    elif len(cleaned_subject) > 60:
        errors.append("Subject name must be 60 characters or fewer.")

    if material_type not in MATERIAL_TYPES:
        errors.append("Please choose a valid material type.")

    if unit_chapter and len(unit_chapter.strip()) > 100:
        errors.append("Unit or chapter name must be 100 characters or fewer.")

    if description and len(description.strip()) > 500:
        errors.append("Description must be 500 characters or fewer.")

    return ValidationResult(is_valid=len(errors) == 0, errors=errors)
