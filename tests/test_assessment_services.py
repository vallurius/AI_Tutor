"""End-to-end unit tests for Phase 3 question generation, evaluation, mastery, mistakes, and isolation."""

from __future__ import annotations

import json
from typing import Any, Dict, List

import pytest

from config import (
    ASSESSMENT_STATUS_COMPLETED,
    ASSESSMENT_STATUS_IN_PROGRESS,
    ASSESSMENT_STATUS_PAUSED,
    MASTERY_NEEDS_FOUNDATION,
    MASTERY_NOT_ASSESSED,
    MASTERY_NOT_ENOUGH_EVIDENCE,
    MASTERY_STRONG,
)
from database.db_manager import DatabaseManager
from models.curriculum_models import (
    CurriculumAnalysisModel,
    PrerequisiteItem,
    TopicModel,
    UnitModel,
)
from services.answer_evaluator import AnswerEvaluator
from services.assessment_service import AssessmentService, DuplicateSubmissionError
from services.graph_service import GraphService
from services.llm_service import GroqLLMService, LLMRateLimitError
from services.mastery_service import MasteryService
from services.math_evaluator import MathEvaluator
from services.mistake_analysis_service import MistakeAnalysisService
from services.question_generator import QuestionGenerator
from services.question_validator import QuestionValidator
from services.recommendation_service import RecommendationService
from tests.conftest import MockChatGroq, make_text_pdf


def _seed_student_and_curriculum(temp_env: Dict[str, Any], name: str = "Maya") -> Dict[str, Any]:
    student = temp_env["student_service"].create_student(
        name=name,
        grade_level="Grade 8",
        subjects=["Mathematics"],
        learning_preferences=["Step-by-step explanations"],
        onboarding_completed=True,
    )
    temp_env["student_service"].set_ai_consent(student["id"], granted=True)
    doc = temp_env["document_service"].upload_document(
        student_id=student["id"],
        filename="algebra_units45.pdf",
        file_bytes=make_text_pdf(
            [
                "Unit 4: Linear Equations y = mx + b and solving inequalities with negative numbers.",
                "Unit 5: Graphing absolute value functions y = |x - h| + k and vertex transformations.",
            ]
        ),
        subject="Mathematics",
        unit_chapter="Units 4 & 5",
        material_type="Study guide",
    )
    curr = CurriculumAnalysisModel(
        student_id=student["id"],
        subject="Mathematics",
        curriculum_status="ready",
        summary="Linear equations, inequalities, and absolute value graphs.",
        units=[
            UnitModel(
                unit_id="unit_lin",
                name="Unit 4: Equations & Inequalities",
                display_order=1,
                topics=[
                    TopicModel(
                        topic_id="top_eq",
                        name="Linear Equations",
                        difficulty_level="Beginner",
                        learning_objectives=["Solve two-step linear equations"],
                        suggested_learning_order=1,
                    ),
                    TopicModel(
                        topic_id="top_ineq",
                        name="Linear Inequalities",
                        difficulty_level="Intermediate",
                        learning_objectives=["Solve inequalities with negative coefficients"],
                        prerequisites=[
                            PrerequisiteItem(name="Linear Equations", source="explicit")
                        ],
                        suggested_learning_order=2,
                    ),
                ],
            ),
            UnitModel(
                unit_id="unit_abs",
                name="Unit 5: Absolute Value",
                display_order=2,
                topics=[
                    TopicModel(
                        topic_id="top_abs",
                        name="Absolute Value Graphs",
                        difficulty_level="Advanced",
                        learning_objectives=["Identify vertex from graph"],
                        prerequisites=[
                            PrerequisiteItem(name="Linear Equations", source="ai_inferred")
                        ],
                        suggested_learning_order=3,
                    ),
                ],
            ),
        ],
    )
    saved_curr = temp_env["db"].save_curriculum_analysis(curr)
    return {"student": temp_env["student_service"].get_student(student["id"]), "doc": doc, "curriculum": saved_curr}


def _build_assessment_stack(
    temp_env: Dict[str, Any],
    mock_responses: List[Any],
    batch_size: int = 4,
    max_retries: int = 0,
) -> Dict[str, Any]:
    mock_client = MockChatGroq(mock_responses)
    llm = GroqLLMService(
        db_manager=temp_env["db"],
        model="mock-groq",
        max_retries=max_retries,
        chat_client=mock_client,
        sleep_fn=lambda _s: None,
    )
    me = MathEvaluator()
    gs = GraphService(me)
    val = QuestionValidator(me, gs)
    gen = QuestionGenerator(
        db_manager=temp_env["db"],
        llm_service=llm,
        retrieval_service=temp_env["retrieval_service"],
        validator=val,
        batch_size=batch_size,
    )
    ev = AnswerEvaluator(me, llm)
    ms = MistakeAnalysisService(llm)
    mast = MasteryService(min_questions_for_classification=3)
    rec = RecommendationService()
    svc = AssessmentService(
        db_manager=temp_env["db"],
        question_generator=gen,
        answer_evaluator=ev,
        mistake_service=ms,
        mastery_service=mast,
        recommendation_service=rec,
    )
    return {"service": svc, "mock_client": mock_client, "llm": llm}


def _make_valid_batch_json(doc_id: int, doc_name: str, items: List[Dict[str, Any]]) -> str:
    questions = []
    for it in items:
        q = {
            "unit_id": it.get("unit_id", "unit_lin"),
            "unit_name": it.get("unit_name", "Unit 4: Equations & Inequalities"),
            "topic_id": it["topic_id"],
            "topic_name": it["topic_name"],
            "learning_objective": it.get("objective", "Demonstrate skill"),
            "question_type": it["question_type"],
            "question_text": it["question_text"],
            "answer_options": it.get("answer_options", []),
            "correct_answer": it["correct_answer"],
            "accepted_alternative_answers": it.get("alternatives", []),
            "explanation": it.get("explanation", "Apply inverse operations step by step."),
            "step_by_step_solution": ["Step 1: Isolate the variable.", "Step 2: Simplify."],
            "difficulty_level": it.get("difficulty_level", "Intermediate"),
            "estimated_completion_seconds": 60,
            "hint": "Start by isolating the variable term.",
            "common_misconception": it.get("misconception", "Forgetting to flip sign."),
            "source_references": [
                {"document_id": doc_id, "document_name": doc_name, "page_number": 1}
            ],
            "graph_spec": it.get("graph_spec"),
        }
        questions.append(q)
    return json.dumps({"questions": questions, "insufficient_topics": [], "warnings": []})


def test_diagnostic_lifecycle_answer_protection_mastery_mistakes_and_recommendations(
    temp_env: Dict[str, Any],
) -> None:
    seeded = _seed_student_and_curriculum(temp_env)
    student = seeded["student"]
    doc = seeded["doc"]

    # 6 questions: 3 on Linear Equations (all correct -> Strong Understanding),
    # 3 on Linear Inequalities (all wrong with sign reversal error -> Needs Foundation!)
    # Absolute Value Graphs is NOT included -> Not Assessed
    batch_items = [
        {
            "topic_id": "top_eq",
            "topic_name": "Linear Equations",
            "question_type": "multiple_choice",
            "question_text": "Solve for x: $3x - 6 = 9$.",
            "answer_options": ["5", "1", "3", "-5"],
            "correct_answer": "5",
        },
        {
            "topic_id": "top_ineq",
            "topic_name": "Linear Inequalities",
            "question_type": "mathematical_expression",
            "question_text": "Solve the inequality: $-2x \\ge 8$.",
            "correct_answer": "x <= -4",
        },
        {
            "topic_id": "top_eq",
            "topic_name": "Linear Equations",
            "question_type": "numerical",
            "question_text": "What value of x satisfies $4x = 3$? Write as a fraction or decimal.",
            "correct_answer": "3/4",
        },
        {
            "topic_id": "top_ineq",
            "topic_name": "Linear Inequalities",
            "question_type": "mathematical_expression",
            "question_text": "Solve for x: $-3x < 12$.",
            "correct_answer": "x > -4",
        },
        {
            "topic_id": "top_eq",
            "topic_name": "Linear Equations",
            "question_type": "true_false",
            "question_text": "True or False: The equation $y = 2x + 1$ has slope 2.",
            "answer_options": ["True", "False"],
            "correct_answer": "True",
        },
        {
            "topic_id": "top_ineq",
            "topic_name": "Linear Inequalities",
            "question_type": "mathematical_expression",
            "question_text": "Solve the inequality: $-5x \\le 15$.",
            "correct_answer": "x >= -3",
        },
    ]

    # Batch size 6 -> 1 generation call (all deterministic grading -> 0 LLM eval calls!)
    stack = _build_assessment_stack(
        temp_env,
        [_make_valid_batch_json(doc["id"], doc["original_filename"], batch_items)],
        batch_size=6,
    )
    svc: AssessmentService = stack["service"]

    launch = svc.start_assessment(
        student_id=student["id"],
        subject="Mathematics",
        mode="Diagnostic Assessment",
        selected_unit_ids=["unit_lin"],
        selected_topic_ids=["top_eq", "top_ineq"],
        question_count=6,
    )
    aid = launch["assessment"]["id"]
    assert launch["questions_count"] == 6

    # Verify Diagnostic Answer Protection on active question view
    active_q = svc.get_active_question_for_student(aid, student["id"])
    assert active_q is not None
    assert "correct_answer" not in active_q
    assert "explanation" not in active_q
    assert "hint" not in active_q
    assert "step_by_step_solution" not in active_q

    # Answer Q1 correctly and confirm diagnostic response does NOT reveal correctness
    q_ids = launch["assessment"]["question_ids"]
    sub1 = svc.submit_answer(aid, student["id"], q_ids[0], "5")
    assert sub1["submitted"] is True
    assert "is_correct" not in sub1
    assert "explanation" not in sub1

    # Duplicate submission on Q1 in Diagnostic mode MUST be blocked!
    with pytest.raises(DuplicateSubmissionError):
        svc.submit_answer(aid, student["id"], q_ids[0], "5")

    # Test Pause & Resume persistence across a fresh DB connection
    paused = svc.pause_assessment(aid, student["id"], elapsed_seconds=45)
    assert paused["status"] == ASSESSMENT_STATUS_PAUSED
    restarted_db = DatabaseManager(temp_env["db_path"])
    persisted = restarted_db.get_assessment(aid, student["id"])
    assert persisted is not None
    assert persisted["status"] == ASSESSMENT_STATUS_PAUSED
    assert persisted["current_question_index"] == 1
    assert persisted["elapsed_seconds"] == 45

    resumed = svc.resume_assessment(aid, student["id"])
    assert resumed["status"] == ASSESSMENT_STATUS_IN_PROGRESS

    # Submit remaining 5 questions (Q3 equivalent decimal 0.75 for 3/4; inequalities wrong sign!)
    svc.submit_answer(aid, student["id"], q_ids[1], "x >= -4")  # Forgot to reverse sign
    svc.submit_answer(aid, student["id"], q_ids[2], "0.75")     # Equivalent to 3/4!
    svc.submit_answer(aid, student["id"], q_ids[3], "x < -4")   # Forgot to reverse sign
    svc.submit_answer(aid, student["id"], q_ids[4], "True")     # Correct
    svc.submit_answer(aid, student["id"], q_ids[5], "x <= -3")  # Forgot to reverse sign

    # Complete assessment (deterministic mistake analysis since mock has no extra responses)
    results = svc.complete_assessment(
        aid, student["id"], elapsed_seconds=180, use_llm_mistake_analysis=False
    )
    final_a = results["assessment"]
    assert final_a["status"] == ASSESSMENT_STATUS_COMPLETED
    assert final_a["correct_count"] == 3
    assert final_a["incorrect_count"] == 3
    assert final_a["score_percentage"] == 50.0

    # Verify mastery bands: Linear Equations = Strong Understanding, Linear Inequalities = Needs Foundation,
    # Absolute Value Graphs = Not Assessed
    mastery_by_topic = {
        m["topic_id"]: m for m in final_a["summary"]["topic_mastery"]
    }
    assert mastery_by_topic["top_eq"]["mastery_category"] == MASTERY_STRONG
    assert mastery_by_topic["top_ineq"]["mastery_category"] == MASTERY_NEEDS_FOUNDATION
    assert mastery_by_topic["top_abs"]["mastery_category"] == MASTERY_NOT_ASSESSED

    # Verify confirmed mistake pattern for repeated inequality sign errors
    assert any("inequality sign" in p.lower() for p in final_a["summary"]["pattern_summary"])
    assert all(m["mistake_category"] == "Sign error" for m in results["mistakes"])
    assert all(m["evidence_basis"] == "confirmed_pattern" for m in results["mistakes"])

    # Recommendations must NOT recommend revising Linear Equations (already Strong Understanding!)
    rec_titles = " ".join(r["title"] for r in results["recommendations"]).lower()
    assert "inequalit" in rec_titles or "sign" in rec_titles
    assert "build core fundamentals in linear equations" not in rec_titles


def test_insufficient_mastery_evidence_and_practice_hints_not_counted_as_independent(
    temp_env: Dict[str, Any],
) -> None:
    seeded = _seed_student_and_curriculum(temp_env)
    student = seeded["student"]
    doc = seeded["doc"]

    # Only 2 questions on Linear Equations (< min 3 -> Not Enough Evidence!)
    batch_items = [
        {
            "topic_id": "top_eq",
            "topic_name": "Linear Equations",
            "question_type": "multiple_choice",
            "question_text": "Solve for x: $2x = 10$.",
            "answer_options": ["5", "2", "8", "12"],
            "correct_answer": "5",
        },
        {
            "topic_id": "top_eq",
            "topic_name": "Linear Equations",
            "question_type": "multiple_choice",
            "question_text": "Solve for x: $x + 7 = 11$.",
            "answer_options": ["4", "18", "-4", "3"],
            "correct_answer": "4",
        },
    ]

    stack = _build_assessment_stack(
        temp_env,
        [_make_valid_batch_json(doc["id"], doc["original_filename"], batch_items)],
        batch_size=2,
    )
    svc: AssessmentService = stack["service"]

    launch = svc.start_assessment(
        student_id=student["id"],
        subject="Mathematics",
        mode="Practice Quiz",
        selected_unit_ids=["unit_lin"],
        selected_topic_ids=["top_eq"],
        question_count=2,
    )
    aid = launch["assessment"]["id"]
    q_ids = launch["assessment"]["question_ids"]

    # Practice Quiz exposes optional hint in student view
    active_q = svc.get_active_question_for_student(aid, student["id"])
    assert active_q is not None and active_q.get("hint")

    # Q1 answered correctly WITH hint -> is_correct=True, independent_correct=False!
    res1 = svc.submit_answer(aid, student["id"], q_ids[0], "5", hint_used=True)
    assert res1["is_correct"] is True
    assert res1["independent_correct"] is False

    # Q2 wrong on attempt 1, then right on retry attempt 2 -> independent_correct=False!
    svc.advance_practice_question(aid, student["id"])
    res2_wrong = svc.submit_answer(aid, student["id"], q_ids[1], "18", hint_used=False)
    assert res2_wrong["is_correct"] is False
    res2_retry = svc.submit_answer(aid, student["id"], q_ids[1], "4", hint_used=False)
    assert res2_retry["is_correct"] is True
    assert res2_retry["independent_correct"] is False
    assert res2_retry["attempt_count"] == 2

    # Attempts table recorded all 3 attempts separately!
    attempts = temp_env["db"].list_assessment_attempts(aid, student["id"])
    assert len(attempts) == 3

    completed = svc.complete_assessment(aid, student["id"], use_llm_mistake_analysis=False)
    top_eq_m = next(
        m
        for m in completed["assessment"]["summary"]["topic_mastery"]
        if m["topic_id"] == "top_eq"
    )
    assert top_eq_m["mastery_category"] == MASTERY_NOT_ENOUGH_EVIDENCE
    assert top_eq_m["independent_correct"] == 0
    assert top_eq_m["hinted_correct"] == 1
    assert top_eq_m["retry_correct"] == 1


def test_question_caching_rate_limit_checkpoint_resume_and_student_isolation(
    temp_env: Dict[str, Any],
) -> None:
    alice_data = _seed_student_and_curriculum(temp_env, name="Alice")
    bob_data = _seed_student_and_curriculum(temp_env, name="Bob")
    alice = alice_data["student"]
    bob = bob_data["student"]
    doc = alice_data["doc"]

    batch1 = _make_valid_batch_json(
        doc["id"],
        doc["original_filename"],
        [
            {
                "topic_id": "top_eq",
                "topic_name": "Linear Equations",
                "question_type": "multiple_choice",
                "question_text": "Solve for x: $x + 5 = 12$.",
                "answer_options": ["7", "17", "5", "-7"],
                "correct_answer": "7",
            }
        ],
    )
    batch2 = _make_valid_batch_json(
        doc["id"],
        doc["original_filename"],
        [
            {
                "topic_id": "top_eq",
                "topic_name": "Linear Equations",
                "question_type": "multiple_choice",
                "question_text": "Solve for x: $2x - 3 = 11$.",
                "answer_options": ["7", "4", "8", "-7"],
                "correct_answer": "7",
            }
        ],
    )

    class RateLimit429(Exception):
        status_code = 429

    # Run 1: batch 1 succeeds (checkpointed!), batch 2 fails with 429 -> raises LLMRateLimitError
    stack_fail = _build_assessment_stack(
        temp_env, [batch1, RateLimit429("429 quota")], batch_size=1, max_retries=0
    )
    with pytest.raises(LLMRateLimitError):
        stack_fail["service"].start_assessment(
            student_id=alice["id"],
            subject="Mathematics",
            mode="Practice Quiz",
            selected_unit_ids=["unit_lin"],
            selected_topic_ids=["top_eq"],
            question_count=2,
            question_format="All Multiple Choice (Exam Prep)",
        )

    # Run 2: batch 1 is reused from question cache/checkpoint, ONLY 1 Groq call needed for batch 2!
    stack_resume = _build_assessment_stack(temp_env, [batch2], batch_size=1, max_retries=0)
    resumed = stack_resume["service"].start_assessment(
        student_id=alice["id"],
        subject="Mathematics",
        mode="Practice Quiz",
        selected_unit_ids=["unit_lin"],
        selected_topic_ids=["top_eq"],
        question_count=2,
        question_format="All Multiple Choice (Exam Prep)",
    )
    assert resumed["questions_count"] == 2
    assert len(stack_resume["mock_client"].calls) == 1

    # Run 3 (Practice Quiz with same criteria): BOTH questions served from SQLite cache (0 Groq calls!)
    stack_cached = _build_assessment_stack(temp_env, [], batch_size=1, max_retries=0)
    cached_launch = stack_cached["service"].start_assessment(
        student_id=alice["id"],
        subject="Mathematics",
        mode="Practice Quiz",
        selected_unit_ids=["unit_lin"],
        selected_topic_ids=["top_eq"],
        question_count=2,
        question_format="All Multiple Choice (Exam Prep)",
    )
    assert cached_launch["reused_count"] == 2
    assert cached_launch["generated_count"] == 0
    assert len(stack_cached["mock_client"].calls) == 0

    # Student-level isolation: Bob cannot view Alice's assessment, questions, or history!
    alice_aid = resumed["assessment"]["id"]
    assert stack_cached["service"].get_assessment(alice_aid, bob["id"]) is None
    assert stack_cached["service"].list_assessments(bob["id"]) == []
    assert temp_env["db"].find_cached_questions(bob["id"], "Mathematics") == []
