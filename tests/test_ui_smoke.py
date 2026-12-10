"""Headless Streamlit AppTest tests verifying onboarding and all workspace views render cleanly."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest


def test_full_onboarding_and_workspace_navigation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Walk through Steps 1-5 of onboarding and navigate across all workspace views."""
    import config

    monkeypatch.setattr(config, "DATABASE_PATH", tmp_path / "edumind.db")
    monkeypatch.setattr(config, "UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setattr(config, "EXTRACTED_DIR", tmp_path / "extracted")

    at = AppTest.from_file("app.py", default_timeout=20)
    at.run()
    assert not at.exception

    # Step 1: Enter student name and advance
    at.text_input(key="onb_s1_name").input("Maya Patel")
    at.button(key="onb_s1_next").click().run()
    assert not at.exception
    assert at.session_state["onboarding_step"] == 2

    # Step 2: Advance with default subjects & learning preferences
    at.button(key="onb_s2_next").click().run()
    assert not at.exception
    assert at.session_state["onboarding_step"] == 3

    # Step 3: Advance to Review
    at.button(key="onb_s3_next").click().run()
    assert not at.exception
    assert at.session_state["onboarding_step"] == 4

    # Step 4: Advance to Complete Setup
    at.button(key="onb_s4_next").click().run()
    assert not at.exception
    assert at.session_state["onboarding_step"] == 5

    # Step 5: Complete setup -> automatic navigation to Dashboard
    at.button(key="onb_s5_finish").click().run()
    assert not at.exception
    assert at.session_state["current_page"] == "dashboard"
    assert at.session_state["active_student_id"] is not None

    # Navigate to Upload Materials
    at.button(key="dash_nav_upload").click().run()
    assert not at.exception
    assert at.session_state["current_page"] == "upload"

    # Navigate to Study Material Library
    at.button(key="side_nav_library").click().run()
    assert not at.exception
    assert at.session_state["current_page"] == "library"

    # Navigate to Manage Profile
    at.button(key="side_nav_profile").click().run()
    assert not at.exception
    assert at.session_state["current_page"] == "profile"


def test_returning_student_bypasses_onboarding_directly_to_dashboard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify returning students can click their profile to enter dashboard directly."""
    import config
    from database.db_manager import DatabaseManager
    from services.student_service import StudentService

    db_path = tmp_path / "edumind_ret.db"
    up_dir = tmp_path / "uploads_ret"
    ex_dir = tmp_path / "extracted_ret"
    monkeypatch.setattr(config, "DATABASE_PATH", db_path)
    monkeypatch.setattr(config, "UPLOAD_DIR", up_dir)
    monkeypatch.setattr(config, "EXTRACTED_DIR", ex_dir)

    db = DatabaseManager(db_path)
    svc = StudentService(db, upload_dir=up_dir, extracted_dir=ex_dir)
    student = svc.create_student(
        name="Aarav Sharma",
        grade_level="Grade 9",
        subjects=["Physics", "Mathematics"],
        learning_preferences=["Step-by-step explanations"],
        onboarding_completed=True,
    )

    at = AppTest.from_file("app.py", default_timeout=20)
    at.run()
    assert not at.exception

    # One click on returning student button opens Dashboard immediately
    at.button(key=f"onb_return_{student['id']}").click().run()
    assert not at.exception
    assert at.session_state["current_page"] == "dashboard"
    assert at.session_state["active_student_id"] == student["id"]


def test_library_renders_populated_documents_and_preview_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Study Material Library renders populated docs, preview, and edit form cleanly."""
    import config
    from database.db_manager import DatabaseManager
    from services.document_processor import DocumentProcessor
    from services.document_service import DocumentService
    from services.student_service import StudentService
    from tests.conftest import make_image_bytes, make_text_pdf

    db_path = tmp_path / "edumind_lib.db"
    up_dir = tmp_path / "uploads_lib"
    ex_dir = tmp_path / "extracted_lib"
    monkeypatch.setattr(config, "DATABASE_PATH", db_path)
    monkeypatch.setattr(config, "UPLOAD_DIR", up_dir)
    monkeypatch.setattr(config, "EXTRACTED_DIR", ex_dir)

    db = DatabaseManager(db_path)
    student_svc = StudentService(db, upload_dir=up_dir, extracted_dir=ex_dir)
    doc_svc = DocumentService(db, DocumentProcessor(), upload_dir=up_dir, extracted_dir=ex_dir)

    student = student_svc.create_student(
        name="Sofia Lin",
        grade_level="Grade 11",
        subjects=["Chemistry", "Mathematics"],
        learning_preferences=["Visual explanations", "Real-world examples"],
        onboarding_completed=True,
    )
    pdf_doc = doc_svc.upload_document(
        student_id=student["id"],
        filename="stoichiometry_notes.pdf",
        file_bytes=make_text_pdf(
            [
                "Page 1: Balancing chemical equations and molar ratios.",
                "Page 2: Limiting reactants and theoretical yield calculations.",
            ]
        ),
        subject="Chemistry",
        unit_chapter="Unit 4",
        material_type="Study guide",
        description="Midterm prep",
    )
    doc_svc.upload_document(
        student_id=student["id"],
        filename="periodic_chart.png",
        file_bytes=make_image_bytes("PNG"),
        subject="Chemistry",
        unit_chapter="Unit 1",
        material_type="Formula sheet",
    )

    at = AppTest.from_file("app.py", default_timeout=20)
    at.run()
    assert not at.exception

    # Open Sofia's dashboard and navigate to Library
    at.button(key=f"onb_return_{student['id']}").click().run()
    assert not at.exception
    at.button(key="dash_nav_library").click().run()
    assert not at.exception
    assert at.session_state["current_page"] == "library"

    # Toggle Preview on PDF document
    at.button(key=f"btn_prev_{pdf_doc['id']}").click().run()
    assert not at.exception

    # Toggle Edit Metadata on PDF document
    at.button(key=f"btn_edit_{pdf_doc['id']}").click().run()
    assert not at.exception
