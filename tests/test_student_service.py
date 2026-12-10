"""Unit tests for StudentService and persistent SQLite student profile operations."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import pytest

from database.db_manager import DatabaseManager
from services.student_service import NotFoundError, StudentService, ValidationError


def test_create_and_persist_student_across_restarts(temp_env: Dict[str, Any]) -> None:
    student_service: StudentService = temp_env["student_service"]
    db_path: Path = temp_env["db_path"]

    created = student_service.create_student(
        name="  Maya   Patel ",
        grade_level="Grade 8",
        school_name="Lincoln Middle School",
        curriculum="Common Core",
        subjects=["Mathematics", "Science", "mathematics"],
        learning_preferences=["Visual explanations", "Step-by-step explanations"],
        difficulty_level="Automatically adaptive",
        daily_study_duration=60,
        preferred_break_duration=10,
        learning_goals="Master quadratic equations and chemistry basics.",
        onboarding_completed=True,
    )

    assert created["id"] > 0
    assert created["name"] == "Maya Patel"
    assert created["subjects"] == ["Mathematics", "Science"]
    assert created["onboarding_completed"] is True

    # Simulate application restart with a fresh DatabaseManager and StudentService
    restarted_db = DatabaseManager(db_path=db_path)
    restarted_service = StudentService(
        db_manager=restarted_db,
        upload_dir=temp_env["upload_dir"],
        extracted_dir=temp_env["extracted_dir"],
    )
    fetched = restarted_service.get_student(created["id"])
    assert fetched is not None
    assert fetched["name"] == "Maya Patel"
    assert fetched["grade_level"] == "Grade 8"
    assert fetched["school_name"] == "Lincoln Middle School"
    assert fetched["curriculum"] == "Common Core"
    assert fetched["daily_study_duration"] == 60
    assert fetched["preferred_break_duration"] == 10


def test_multiple_student_profiles(temp_env: Dict[str, Any]) -> None:
    student_service: StudentService = temp_env["student_service"]

    s1 = student_service.create_student(
        name="Aarav",
        grade_level="Grade 5",
        subjects=["Mathematics"],
        learning_preferences=["Visual explanations"],
    )
    s2 = student_service.create_student(
        name="Sofia",
        grade_level="Grade 10",
        subjects=["Physics", "Chemistry"],
        learning_preferences=["Practice-based learning"],
    )

    students = student_service.list_students()
    assert len(students) == 2
    assert {s["id"] for s in students} == {s1["id"], s2["id"]}


def test_update_student_and_complete_onboarding(temp_env: Dict[str, Any]) -> None:
    student_service: StudentService = temp_env["student_service"]

    draft = student_service.create_student(
        name="Liam Chen",
        grade_level="Grade 7",
        subjects=[],
        learning_preferences=["Visual explanations"],
        allow_draft=True,
    )
    assert draft["onboarding_completed"] is False

    # Cannot complete onboarding until at least one subject is configured
    with pytest.raises(ValidationError):
        student_service.complete_onboarding(draft["id"])

    updated = student_service.update_student(
        student_id=draft["id"],
        name="Liam Chen",
        grade_level="Grade 8",
        subjects=["Mathematics", "History"],
        learning_preferences=["Step-by-step explanations", "Real-world examples"],
        difficulty_level="Intermediate",
        daily_study_duration=45,
        preferred_break_duration=15,
        learning_goals="Improve essay writing and algebra.",
    )
    assert updated["grade_level"] == "Grade 8"
    assert updated["difficulty_level"] == "Intermediate"

    completed = student_service.complete_onboarding(draft["id"])
    assert completed["onboarding_completed"] is True


def test_student_validation_rejects_invalid_inputs(temp_env: Dict[str, Any]) -> None:
    student_service: StudentService = temp_env["student_service"]

    with pytest.raises(ValidationError):
        student_service.create_student(
            name="",
            grade_level="Grade 6",
            subjects=["Mathematics"],
            learning_preferences=["Visual explanations"],
        )

    with pytest.raises(ValidationError):
        student_service.create_student(
            name="Emma",
            grade_level="Grade 15",
            subjects=["Mathematics"],
            learning_preferences=["Visual explanations"],
        )

    with pytest.raises(ValidationError):
        student_service.create_student(
            name="Emma",
            grade_level="Grade 6",
            subjects=[],
            learning_preferences=["Visual explanations"],
        )

    with pytest.raises(ValidationError):
        student_service.create_student(
            name="Emma",
            grade_level="Grade 6",
            subjects=["Mathematics"],
            learning_preferences=["Visual explanations"],
            daily_study_duration=5,  # Below minimum
        )


def test_delete_student_requires_confirmation_and_cascades_files(
    temp_env: Dict[str, Any],
) -> None:
    student_service: StudentService = temp_env["student_service"]
    document_service = temp_env["document_service"]

    student = student_service.create_student(
        name="Noah Kim",
        grade_level="Grade 9",
        subjects=["Biology"],
        learning_preferences=["Real-world examples"],
        onboarding_completed=True,
    )

    doc = document_service.upload_document(
        student_id=student["id"],
        filename="cell_notes.txt",
        file_bytes=b"Mitochondria are the powerhouses of the cell.",
        subject="Biology",
        material_type="Class notes",
    )

    uploaded_path = Path(doc["file_path"])
    extracted_path = Path(doc["extracted_path"])
    assert uploaded_path.exists()
    assert extracted_path.exists()

    # Deletion must fail without explicit confirmation
    with pytest.raises(ValidationError):
        student_service.delete_student(student["id"], confirmed=False)

    assert student_service.get_student(student["id"]) is not None

    # Confirmed deletion removes profile, DB docs, and disk directories
    assert student_service.delete_student(student["id"], confirmed=True) is True
    assert student_service.get_student(student["id"]) is None
    assert document_service.list_documents(student["id"]) == []
    assert not uploaded_path.exists()
    assert not extracted_path.exists()

    # Deleting non-existent student raises NotFoundError
    with pytest.raises(NotFoundError):
        student_service.delete_student(student["id"], confirmed=True)
