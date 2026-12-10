"""Headless Streamlit AppTest tests verifying Phase 1 and Phase 2 views render cleanly."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from models.curriculum_models import (
    CurriculumAnalysisModel,
    FormulaItem,
    PrerequisiteItem,
    SourceReference,
    SubtopicModel,
    TopicModel,
    UnitModel,
)


def _patch_storage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, suffix: str = "") -> dict:
    import config

    db_path = tmp_path / f"edumind{suffix}.db"
    up_dir = tmp_path / f"uploads{suffix}"
    ex_dir = tmp_path / f"extracted{suffix}"
    vec_dir = tmp_path / f"vector_db{suffix}"
    monkeypatch.setattr(config, "DATABASE_PATH", db_path)
    monkeypatch.setattr(config, "UPLOAD_DIR", up_dir)
    monkeypatch.setattr(config, "EXTRACTED_DIR", ex_dir)
    monkeypatch.setattr(config, "VECTOR_DB_PATH", vec_dir)
    return {
        "db_path": db_path,
        "up_dir": up_dir,
        "ex_dir": ex_dir,
        "vec_dir": vec_dir,
    }


def test_full_onboarding_and_workspace_navigation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Walk through Steps 1-5 of onboarding and navigate across all Phase 1 & Phase 2 views."""
    _patch_storage(tmp_path, monkeypatch, "_onb")

    at = AppTest.from_file("app.py", default_timeout=25)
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

    # Navigate to Index & Analyze (processing)
    at.button(key="side_nav_processing").click().run()
    assert not at.exception
    assert at.session_state["current_page"] == "processing"

    # Navigate to Curriculum Dashboard
    at.button(key="side_nav_curriculum_dashboard").click().run()
    assert not at.exception
    assert at.session_state["current_page"] == "curriculum_dashboard"

    # Navigate to Curriculum Review & Edit
    at.button(key="side_nav_curriculum_review").click().run()
    assert not at.exception
    assert at.session_state["current_page"] == "curriculum_review"

    # Navigate to Study Material Library
    at.button(key="side_nav_library").click().run()
    assert not at.exception
    assert at.session_state["current_page"] == "library"

    # Navigate to Manage Profile
    at.button(key="side_nav_profile").click().run()
    assert not at.exception
    assert at.session_state["current_page"] == "profile"

    # Navigate to hidden Developer RAG Testing Interface
    at.button(key="side_nav_dev_rag").click().run()
    assert not at.exception
    assert at.session_state["current_page"] == "developer_tools"


def test_returning_student_bypasses_onboarding_directly_to_dashboard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify returning students can click their profile to enter dashboard directly."""
    paths = _patch_storage(tmp_path, monkeypatch, "_ret")
    from database.db_manager import DatabaseManager
    from services.student_service import StudentService

    db = DatabaseManager(paths["db_path"])
    svc = StudentService(db, upload_dir=paths["up_dir"], extracted_dir=paths["ex_dir"])
    student = svc.create_student(
        name="Aarav Sharma",
        grade_level="Grade 9",
        subjects=["Physics", "Mathematics"],
        learning_preferences=["Step-by-step explanations"],
        onboarding_completed=True,
    )

    at = AppTest.from_file("app.py", default_timeout=25)
    at.run()
    assert not at.exception

    at.button(key=f"onb_return_{student['id']}").click().run()
    assert not at.exception
    assert at.session_state["current_page"] == "dashboard"
    assert at.session_state["active_student_id"] == student["id"]


def test_populated_library_and_curriculum_dashboard_render_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify populated Material Library, Curriculum Dashboard (Plotly + LaTeX), and Review render cleanly."""
    paths = _patch_storage(tmp_path, monkeypatch, "_pop")
    from database.db_manager import DatabaseManager
    from services.document_processor import DocumentProcessor
    from services.document_service import DocumentService
    from services.student_service import StudentService
    from tests.conftest import make_image_bytes, make_text_pdf

    db = DatabaseManager(paths["db_path"])
    student_svc = StudentService(db, upload_dir=paths["up_dir"], extracted_dir=paths["ex_dir"])
    doc_svc = DocumentService(
        db, DocumentProcessor(), upload_dir=paths["up_dir"], extracted_dir=paths["ex_dir"]
    )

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

    # Seed a persisted structured curriculum directly in SQLite (no live Groq call!)
    curriculum = CurriculumAnalysisModel(
        student_id=student["id"],
        subject="Chemistry",
        curriculum_status="ready",
        summary="Covers balanced equations and stoichiometry yield calculations.",
        units=[
            UnitModel(
                name="Unit 4: Stoichiometry",
                description="Quantitative relationships in chemical reactions.",
                display_order=1,
                topics=[
                    TopicModel(
                        name="Balancing Chemical Equations",
                        description="Conserve mass across reactants and products.",
                        difficulty_level="Beginner",
                        estimated_study_minutes=30,
                        subtopics=[SubtopicModel(name="Molar Ratios", description="Coefficients")],
                        learning_objectives=["Balance multi-step chemical equations."],
                        key_concepts=["Conservation of Mass"],
                        important_formulas=[
                            FormulaItem(expression="n = \\frac{m}{M}", description="Moles from mass")
                        ],
                        prerequisites=[
                            PrerequisiteItem(name="Chemical Formulas", source="ai_inferred")
                        ],
                        source_references=[
                            SourceReference(
                                document_id=pdf_doc["id"],
                                document_name=pdf_doc["original_filename"],
                                unit_chapter="Unit 4",
                                page_number=1,
                            )
                        ],
                        suggested_learning_order=1,
                    ),
                    TopicModel(
                        name="Limiting Reactants",
                        description="Identify which reactant runs out first.",
                        difficulty_level="Intermediate",
                        estimated_study_minutes=45,
                        prerequisites=[
                            PrerequisiteItem(name="Balancing Chemical Equations", source="explicit")
                        ],
                        source_references=[
                            SourceReference(
                                document_id=pdf_doc["id"],
                                document_name=pdf_doc["original_filename"],
                                unit_chapter="Unit 4",
                                page_number=2,
                            )
                        ],
                        suggested_learning_order=2,
                    ),
                ],
            )
        ],
    )
    db.save_curriculum_analysis(curriculum)

    at = AppTest.from_file("app.py", default_timeout=25)
    at.run()
    assert not at.exception

    # Returning student -> Dashboard -> Curriculum Dashboard -> Curriculum Review -> Library
    at.button(key=f"onb_return_{student['id']}").click().run()
    assert not at.exception

    at.button(key="side_nav_curriculum_dashboard").click().run()
    assert not at.exception
    assert at.session_state["current_page"] == "curriculum_dashboard"

    at.button(key="curr_go_review").click().run()
    assert not at.exception
    assert at.session_state["current_page"] == "curriculum_review"

    at.button(key="side_nav_library").click().run()
    assert not at.exception

    # Verify student Material Library has NO Download or Preview Text actions
    button_labels = [b.label for b in at.button]
    assert not any("Download" in lbl for lbl in button_labels)
    assert not any("Preview Text" in lbl for lbl in button_labels)
    assert "Edit Details" in button_labels
    assert "Remove" in button_labels

    # Verify student-friendly readiness badges appear and no code-block HTML leakage occurs
    rendered_md = " ".join(m.value for m in at.markdown)
    assert "Ready for Learning" in rendered_md
    assert "Needs Attention" in rendered_md
    assert len(at.code) == 0

    # Verify Edit Details and Remove confirmation flow
    at.button(key=f"btn_edit_{pdf_doc['id']}").click().run()
    assert not at.exception

    at.button(key=f"btn_del_{pdf_doc['id']}").click().run()
    assert not at.exception
    assert any(b.label == "Confirm Remove" for b in at.button)

    # Verify Continue to Curriculum Analysis button navigates to processing
    at.button(key="lib_continue_curriculum").click().run()
    assert not at.exception
    assert at.session_state["current_page"] == "processing"

    # Verify Developer Tools renders extraction preview & technical metadata cleanly
    at.button(key="side_nav_dev_rag").click().run()
    assert not at.exception
    assert at.session_state["current_page"] == "developer_tools"


def test_unfinished_draft_student_remains_visible_and_resumable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify draft profiles created before finishing Step 5 are still visible and resumable."""
    paths = _patch_storage(tmp_path, monkeypatch, "_draft")
    from database.db_manager import DatabaseManager
    from services.student_service import StudentService

    db = DatabaseManager(paths["db_path"])
    svc = StudentService(db, upload_dir=paths["up_dir"], extracted_dir=paths["ex_dir"])
    draft = svc.create_student(
        name="Kiran Rao",
        grade_level="Grade 6",
        subjects=["Mathematics"],
        learning_preferences=["Visual explanations"],
        onboarding_completed=False,
    )

    at = AppTest.from_file("app.py", default_timeout=25)
    at.run()
    assert not at.exception

    # Draft profile appears under Resume Unfinished Profile Setup and resumes at Step 3
    at.button(key=f"onb_resume_{draft['id']}").click().run()
    assert not at.exception
    assert at.session_state["onboarding_student_id"] == draft["id"]
    assert at.session_state["onboarding_step"] == 3


def test_phase3_assessment_setup_session_results_mistakes_and_history_ui(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify all Phase 3 assessment views render cleanly with graphs, results, and mistake review."""
    paths = _patch_storage(tmp_path, monkeypatch, "_p3ui")
    from database.db_manager import DatabaseManager
    from models.assessment_models import (
        GraphFunctionSpec,
        GraphSpec,
        QuestionModel,
        compute_question_text_hash,
    )
    from services.student_service import StudentService

    db = DatabaseManager(paths["db_path"])
    student_svc = StudentService(db, upload_dir=paths["up_dir"], extracted_dir=paths["ex_dir"])
    student = student_svc.create_student(
        name="Elena Cruz",
        grade_level="Grade 9",
        subjects=["Mathematics"],
        learning_preferences=["Visual explanations"],
        onboarding_completed=True,
    )

    # Seed curriculum + 2 validated questions (including a graph-based question!) + 1 active assessment
    curr = CurriculumAnalysisModel(
        student_id=student["id"],
        subject="Mathematics",
        curriculum_status="ready",
        summary="Algebra foundations.",
        units=[
            UnitModel(
                unit_id="u1",
                name="Unit 1: Functions",
                display_order=1,
                topics=[
                    TopicModel(
                        topic_id="t1",
                        name="Linear Graphs",
                        difficulty_level="Beginner",
                        learning_objectives=["Find slope from a line graph"],
                        suggested_learning_order=1,
                    )
                ],
            )
        ],
    )
    db.save_curriculum_analysis(curr)

    q1 = QuestionModel(
        question_id="q_graph_1",
        student_id=student["id"],
        subject="Mathematics",
        unit_id="u1",
        unit_name="Unit 1: Functions",
        topic_id="t1",
        topic_name="Linear Graphs",
        question_type="graph_based",
        question_text="What is the slope of the line $f(x)$ shown in the graph?",
        answer_options=["2", "-2", "1/2", "3"],
        correct_answer="2",
        explanation="The line rises 2 units for every 1 unit right.",
        step_by_step_solution=["Pick points (0, -1) and (1, 1).", "Slope = (1 - (-1)) / (1 - 0) = 2."],
        difficulty_level="Beginner",
        graph_spec=GraphSpec(
            graph_type="linear",
            title="Graph of f(x)",
            functions=[GraphFunctionSpec(expression="2*x - 1", label="f(x)")],
        ),
        validation_status="valid",
    )
    q1_data = q1.model_dump()
    q1_data["question_hash"] = compute_question_text_hash(q1.question_text)
    db.save_question(q1_data)

    assessment = db.create_assessment(
        {
            "student_id": student["id"],
            "subject": "Mathematics",
            "mode": "Diagnostic Assessment",
            "selected_units": ["u1"],
            "selected_topics": ["t1"],
            "requested_question_count": 1,
            "question_ids": ["q_graph_1"],
            "status": "in_progress",
            "current_question_index": 0,
        }
    )

    at = AppTest.from_file("app.py", default_timeout=25)
    at.run()
    assert not at.exception

    # Open Dashboard -> Assessment Setup -> Resume seeded graph assessment -> Answer wrong -> Results -> Mistakes -> History
    at.button(key=f"onb_return_{student['id']}").click().run()
    assert not at.exception

    at.button(key="dash_nav_assess").click().run()
    assert not at.exception
    assert at.session_state["current_page"] == "assessment_setup"

    at.button(key=f"setup_resume_{assessment['id']}").click().run()
    assert not at.exception
    assert at.session_state["current_page"] == "assessment_session"

    # Submit an incorrect option on the single-question graph diagnostic -> auto-completes to Results!
    at.radio(key=f"sess_ans_{assessment['id']}_q_graph_1").set_value("-2")
    at.button(key=f"btn_submit_{assessment['id']}_q_graph_1").click().run()
    assert not at.exception
    assert at.session_state["current_page"] == "assessment_results"

    # Navigate to Review My Mistakes
    at.button(key="res_go_mistakes").click().run()
    assert not at.exception
    assert at.session_state["current_page"] == "mistake_review"

    # Navigate to Assessment History & My Progress
    at.button(key="side_nav_assessment_history").click().run()
    assert not at.exception
    assert at.session_state["current_page"] == "assessment_history"

    # Navigate to Developer Tools (Assessment & Question Diagnostics tab)
    at.button(key="side_nav_dev_rag").click().run()
    assert not at.exception
    assert at.session_state["current_page"] == "developer_tools"


def test_phase4_tutor_workspace_study_break_and_lesson_summary_ui(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Smoke-test Phase 4 Interactive AI Tutor, Interactive Graph, Study Break, and Lesson Summary."""
    paths = _patch_storage(tmp_path, monkeypatch, "_p4")
    from database.db_manager import DatabaseManager
    from models.curriculum_models import CurriculumAnalysisModel, TopicModel, UnitModel
    from services.student_service import StudentService

    db = DatabaseManager(paths["db_path"])
    ss = StudentService(db, upload_dir=paths["up_dir"], extracted_dir=paths["ex_dir"])
    student = ss.create_student(
        name="Zara Patel",
        grade_level="Grade 8",
        subjects=["Mathematics"],
        learning_preferences=["Visual explanations", "Step-by-step explanations"],
        daily_study_duration=30,
        preferred_break_duration=15,
        onboarding_completed=True,
    )
    ss.set_ai_consent(student["id"], True)

    curr = CurriculumAnalysisModel(
        student_id=student["id"],
        subject="Mathematics",
        curriculum_status="ready",
        summary="Linear equations",
        units=[
            UnitModel(
                unit_id="u_p4",
                name="Unit 1: Linear Functions",
                display_order=1,
                topics=[
                    TopicModel(
                        topic_id="t_p4_slope",
                        name="Slope-Intercept Form",
                        description="Graph y = mx + b",
                        difficulty_level="Beginner",
                        estimated_study_minutes=25,
                        learning_objectives=["Identify slope and y-intercept"],
                        suggested_learning_order=1,
                    )
                ],
            )
        ],
    )
    db.save_curriculum_analysis(curr)

    # Seed an active tutor session with a visual message + an active practice question (0 live LLM calls)
    sess = db.create_tutor_session(
        student_id=student["id"],
        subject="Mathematics",
        unit_id="u_p4",
        unit_name="Unit 1: Linear Functions",
        topic_id="t_p4_slope",
        topic_name="Slope-Intercept Form",
        current_objective="Identify slope and y-intercept",
        teaching_stage="WAITING_FOR_ANSWER",
        break_duration_minutes=15,
    )
    db.add_tutor_message(
        session_id=sess["id"],
        student_id=student["id"],
        role="tutor",
        content="Slope measures steepness and b is the y-intercept.",
        message_type="worked_example",
        teaching_stage="SHOWING_EXAMPLE",
        teaching_strategy="Visual explanation",
        structured_payload={
            "response_type": "worked_example",
            "topic_id": "t_p4_slope",
            "teaching_strategy": "Visual explanation",
            "title": "Exploring y = mx + b",
            "explanation": "Use the sliders to watch how slope and y-intercept move the line!",
            "visualization": {
                "viz_type": "linear",
                "title": "Interactive Line",
                "functions": [{"expression": "2*x - 1", "label": "y = 2x - 1"}],
                "interactive_preset": "linear_slope_intercept",
                "interactive_params": {"slope": 2.0, "intercept": -1.0},
            },
        },
    )
    db.update_tutor_session(
        sess["id"],
        student["id"],
        active_question={
            "question_id": "q_p4_ui_1",
            "question_text": "What is the slope of $y = 4x - 2$?",
            "question_type": "numerical",
            "answer_options": [],
            "correct_answer": "4",
            "accepted_alternative_answers": [],
            "hint": "Check the number multiplying x.",
            "explanation": "In y = mx + b, m = 4.",
            "step_by_step_solution": ["Compare with y = mx + b.", "Slope is 4."],
            "is_independent_practice": True,
            "attempt_count": 0,
        },
    )

    at = AppTest.from_file("app.py", default_timeout=25)
    at.run()
    assert not at.exception

    # Returning student -> Dashboard (shows Recommended Next Topic + Continue Learning CTA!)
    at.button(key=f"onb_return_{student['id']}").click().run()
    assert not at.exception
    assert at.session_state["current_page"] == "dashboard"

    # Click primary Continue Learning CTA -> opens seeded tutor session cleanly with interactive graph!
    at.button(key="dash_primary_learn_cta").click().run()
    assert not at.exception
    assert at.session_state["current_page"] == "tutor_workspace"
    assert at.session_state["active_tutor_session_id"] == sess["id"]

    # Submit correct answer locally via SymPy (0 LLM calls!)
    ans_key = f"tutor_q_ans_{sess['id']}_q_p4_ui_1_0"
    at.text_input(key=ans_key).set_value("4")
    at.button(key=f"tutor_submit_ans_{sess['id']}").click().run()
    assert not at.exception

    # Open Study Break screen -> return seamlessly
    brk_btns = [b for b in at.button if b.label == "Take a Break"]
    assert brk_btns
    brk_btns[0].click().run()
    assert not at.exception
    at.button(key=f"brk_skip_{sess['id']}").click().run()
    assert not at.exception

    # Complete Lesson -> Lesson Summary renders cleanly!
    next_btns = [b for b in at.button if b.label == "Next Topic"]
    assert next_btns
    next_btns[0].click().run()
    assert not at.exception
    assert at.session_state["current_page"] == "lesson_summary"
