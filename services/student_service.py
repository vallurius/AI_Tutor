"""Student profile management service with validation and persistent storage."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from config import (
    DEFAULT_BREAK_MINUTES,
    DEFAULT_DAILY_STUDY_MINUTES,
    EXTRACTED_DIR,
    UPLOAD_DIR,
)
from database.db_manager import DatabaseManager
from utils.file_utils import safe_delete_student_directories
from utils.validators import (
    normalize_subjects,
    validate_student_basic_info,
    validate_student_profile,
)


class ServiceError(Exception):
    """Base exception for user-facing service layer errors."""


class ValidationError(ServiceError):
    """Raised when input data fails domain validation."""


class NotFoundError(ServiceError):
    """Raised when a requested entity does not exist."""


class StudentService:
    """Handles creation, retrieval, updating, and deletion of student profiles."""

    def __init__(
        self,
        db_manager: DatabaseManager,
        upload_dir: Path = UPLOAD_DIR,
        extracted_dir: Path = EXTRACTED_DIR,
        vector_store: Optional[Any] = None,
    ) -> None:
        self.db = db_manager
        self.upload_dir = Path(upload_dir).resolve()
        self.extracted_dir = Path(extracted_dir).resolve()
        self.vector_store = vector_store

    def create_student(
        self,
        name: str,
        grade_level: str,
        subjects: Sequence[str],
        learning_preferences: Sequence[str],
        difficulty_level: str = "Automatically adaptive",
        daily_study_duration: int = DEFAULT_DAILY_STUDY_MINUTES,
        preferred_break_duration: int = DEFAULT_BREAK_MINUTES,
        school_name: str = "",
        curriculum: str = "",
        learning_goals: str = "",
        onboarding_completed: bool = False,
        allow_draft: bool = False,
    ) -> Dict[str, Any]:
        """Create and persist a new student profile."""
        cleaned_name = " ".join((name or "").strip().split())
        cleaned_subjects = normalize_subjects(subjects)
        cleaned_prefs = list(dict.fromkeys(learning_preferences))

        if allow_draft:
            validation = validate_student_basic_info(
                name=cleaned_name,
                grade_level=grade_level,
                school_name=school_name,
                curriculum=curriculum,
            )
        else:
            validation = validate_student_profile(
                name=cleaned_name,
                grade_level=grade_level,
                subjects=cleaned_subjects,
                learning_preferences=cleaned_prefs,
                difficulty_level=difficulty_level,
                daily_study_duration=daily_study_duration,
                preferred_break_duration=preferred_break_duration,
                school_name=school_name,
                curriculum=curriculum,
                learning_goals=learning_goals,
            )

        if not validation.is_valid:
            raise ValidationError(validation.error_message)

        return self.db.create_student(
            {
                "name": cleaned_name,
                "grade_level": grade_level,
                "school_name": (school_name or "").strip(),
                "subjects": cleaned_subjects,
                "curriculum": (curriculum or "").strip(),
                "learning_preferences": cleaned_prefs,
                "difficulty_level": difficulty_level,
                "daily_study_duration": int(daily_study_duration),
                "preferred_break_duration": int(preferred_break_duration),
                "learning_goals": (learning_goals or "").strip(),
                "onboarding_completed": bool(onboarding_completed),
            }
        )

    def get_student(self, student_id: int) -> Optional[Dict[str, Any]]:
        """Fetch a student profile by ID."""
        return self.db.get_student(student_id)

    def list_students(self) -> List[Dict[str, Any]]:
        """List all persisted student profiles."""
        return self.db.list_students()

    def update_student(
        self,
        student_id: int,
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
        onboarding_completed: Optional[bool] = None,
        allow_draft: bool = False,
    ) -> Dict[str, Any]:
        """Validate and update an existing student profile."""
        existing = self.db.get_student(student_id)
        if existing is None:
            raise NotFoundError("Student profile could not be found.")

        cleaned_name = " ".join((name or "").strip().split())
        cleaned_subjects = normalize_subjects(subjects)
        cleaned_prefs = list(dict.fromkeys(learning_preferences))

        if allow_draft:
            validation = validate_student_basic_info(
                name=cleaned_name,
                grade_level=grade_level,
                school_name=school_name,
                curriculum=curriculum,
            )
        else:
            validation = validate_student_profile(
                name=cleaned_name,
                grade_level=grade_level,
                subjects=cleaned_subjects,
                learning_preferences=cleaned_prefs,
                difficulty_level=difficulty_level,
                daily_study_duration=daily_study_duration,
                preferred_break_duration=preferred_break_duration,
                school_name=school_name,
                curriculum=curriculum,
                learning_goals=learning_goals,
            )

        if not validation.is_valid:
            raise ValidationError(validation.error_message)

        updates: Dict[str, Any] = {
            "name": cleaned_name,
            "grade_level": grade_level,
            "school_name": (school_name or "").strip(),
            "subjects": cleaned_subjects,
            "curriculum": (curriculum or "").strip(),
            "learning_preferences": cleaned_prefs,
            "difficulty_level": difficulty_level,
            "daily_study_duration": int(daily_study_duration),
            "preferred_break_duration": int(preferred_break_duration),
            "learning_goals": (learning_goals or "").strip(),
        }
        if onboarding_completed is not None:
            updates["onboarding_completed"] = bool(onboarding_completed)

        updated = self.db.update_student(student_id, updates)
        if updated is None:
            raise NotFoundError("Student profile could not be updated.")

        # Invalidate cached curricula if academic grade level or curriculum framework changed
        if (
            existing.get("grade_level") != updated.get("grade_level")
            or existing.get("curriculum", "") != updated.get("curriculum", "")
        ):
            self.db.mark_curriculum_outdated(student_id)

        return updated

    def set_ai_consent(self, student_id: int, granted: bool) -> Dict[str, Any]:
        """Record parent or authorized user consent for external Groq AI analysis."""
        existing = self.db.get_student(student_id)
        if existing is None:
            raise NotFoundError("Student profile could not be found.")
        updated = self.db.update_student_ai_consent(student_id, granted=bool(granted))
        if updated is None:
            raise NotFoundError("Could not update AI consent preference.")
        return updated

    def complete_onboarding(self, student_id: int) -> Dict[str, Any]:
        """Validate full profile completeness and mark onboarding complete."""
        student = self.db.get_student(student_id)
        if student is None:
            raise NotFoundError("Student profile could not be found.")

        validation = validate_student_profile(
            name=student["name"],
            grade_level=student["grade_level"],
            subjects=student["subjects"],
            learning_preferences=student["learning_preferences"],
            difficulty_level=student["difficulty_level"],
            daily_study_duration=student["daily_study_duration"],
            preferred_break_duration=student["preferred_break_duration"],
            school_name=student["school_name"],
            curriculum=student["curriculum"],
            learning_goals=student["learning_goals"],
        )
        if not validation.is_valid:
            raise ValidationError(validation.error_message)

        updated = self.db.update_student(student_id, {"onboarding_completed": True})
        if updated is None:
            raise NotFoundError("Student profile could not be updated.")
        return updated

    def add_subject(self, student_id: int, subject: str) -> Dict[str, Any]:
        """Add a subject to an existing student's profile if not already present."""
        student = self.db.get_student(student_id)
        if student is None:
            raise NotFoundError("Student profile could not be found.")

        cleaned = normalize_subjects(list(student["subjects"]) + [subject])
        updated = self.db.update_student(student_id, {"subjects": cleaned})
        if updated is None:
            raise NotFoundError("Student profile could not be updated.")
        return updated

    def delete_student(self, student_id: int, confirmed: bool = False) -> bool:
        """Delete a student profile and all associated files after explicit confirmation."""
        if not confirmed:
            raise ValidationError(
                "Please confirm profile deletion before removing the student and their materials."
            )

        existing = self.db.get_student(student_id)
        if existing is None:
            raise NotFoundError("Student profile could not be found.")

        deleted = self.db.delete_student(student_id)
        if deleted:
            safe_delete_student_directories(
                student_id=student_id,
                base_upload_dir=self.upload_dir,
                base_extracted_dir=self.extracted_dir,
            )
            if self.vector_store is not None:
                try:
                    self.vector_store.delete_student_vectors(student_id)
                except Exception:
                    pass
        return deleted
