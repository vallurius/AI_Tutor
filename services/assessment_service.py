"""High-level Diagnostic Assessment and Practice Quiz orchestration service."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Sequence

from config import (
    ASSESSMENT_STATUS_COMPLETED,
    ASSESSMENT_STATUS_IN_PROGRESS,
    ASSESSMENT_STATUS_PAUSED,
    MASTERY_DEVELOPING,
    MASTERY_NEEDS_FOUNDATION,
    MASTERY_NEEDS_PRACTICE,
    MASTERY_NOT_ASSESSED,
    MASTERY_NOT_ENOUGH_EVIDENCE,
    MASTERY_STRONG,
)
from database.db_manager import DatabaseManager
from models.assessment_models import AnswerEvaluationResult, QuestionModel
from models.curriculum_models import CurriculumAnalysisModel
from services.answer_evaluator import AnswerEvaluator
from services.mastery_service import MasteryService
from services.mistake_analysis_service import MistakeAnalysisService
from services.question_generator import QuestionGenerator
from services.recommendation_service import RecommendationService
from services.student_service import NotFoundError, ServiceError, ValidationError


class DuplicateSubmissionError(ServiceError):
    """Raised when attempting to submit a second answer to an already-answered diagnostic question."""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class AssessmentService:
    """Manages setup, active question progression, pause/resume, grading, results, and history."""

    def __init__(
        self,
        db_manager: DatabaseManager,
        question_generator: QuestionGenerator,
        answer_evaluator: AnswerEvaluator,
        mistake_service: MistakeAnalysisService,
        mastery_service: MasteryService,
        recommendation_service: RecommendationService,
    ) -> None:
        self.db = db_manager
        self.generator = question_generator
        self.evaluator = answer_evaluator
        self.mistake_service = mistake_service
        self.mastery_service = mastery_service
        self.recommendation_service = recommendation_service

    def start_assessment(
        self,
        student_id: int,
        subject: str,
        mode: str = "Diagnostic Assessment",
        selected_unit_ids: Optional[Sequence[str]] = None,
        selected_topic_ids: Optional[Sequence[str]] = None,
        question_count: int = 10,
        difficulty_setting: str = "Automatically selected",
        question_format: str = "Mixed (Recommended)",
        time_limit_minutes: Optional[int] = None,
        on_progress: Optional[Callable[[str, float], None]] = None,
    ) -> Dict[str, Any]:
        """Generate/reuse validated questions and launch a persistent assessment session."""
        student = self.db.get_student(student_id)
        if student is None:
            raise NotFoundError("Student profile not found.")

        curriculum = self.db.get_curriculum_analysis(student_id, subject)
        if curriculum is None or not curriculum.units:
            raise ValidationError(
                f"No approved curriculum found for {subject}. "
                "Generate your curriculum first before starting an assessment."
            )

        gen_result = self.generator.generate_assessment_questions(
            student=student,
            curriculum=curriculum,
            mode=mode,
            selected_unit_ids=selected_unit_ids,
            selected_topic_ids=selected_topic_ids,
            question_count=question_count,
            difficulty_setting=difficulty_setting,
            question_format=question_format,
            on_progress=on_progress,
        )

        questions: List[QuestionModel] = gen_result["questions"]
        q_ids = [q.question_id for q in questions]
        self.db.increment_question_usage(q_ids, student_id)

        assessment = self.db.create_assessment(
            {
                "student_id": student_id,
                "subject": subject,
                "mode": mode,
                "selected_units": list(selected_unit_ids or []),
                "selected_topics": list(selected_topic_ids or []),
                "requested_question_count": len(q_ids),
                "difficulty_setting": difficulty_setting,
                "question_format": question_format,
                "time_limit_minutes": time_limit_minutes,
                "status": ASSESSMENT_STATUS_IN_PROGRESS,
                "current_question_index": 0,
                "elapsed_seconds": 0,
                "question_ids": q_ids,
            }
        )

        return {
            "assessment": assessment,
            "questions_count": len(q_ids),
            "reused_count": gen_result["reused_count"],
            "generated_count": gen_result["generated_count"],
            "insufficient_topics": gen_result["insufficient_topics"],
            "warnings": gen_result["warnings"],
        }

    def get_assessment(
        self, assessment_id: int, student_id: int
    ) -> Optional[Dict[str, Any]]:
        """Retrieve a student-scoped assessment record."""
        return self.db.get_assessment(assessment_id, student_id)

    def list_assessments(
        self,
        student_id: int,
        subject: Optional[str] = None,
        status: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """List assessment history strictly for student_id."""
        return self.db.list_assessments(student_id, subject=subject, status=status)

    def get_assessment_questions(
        self, assessment_id: int, student_id: int
    ) -> List[QuestionModel]:
        """Return full QuestionModel list for internal grading/results/review."""
        assessment = self.db.get_assessment(assessment_id, student_id)
        if assessment is None:
            raise NotFoundError("Assessment not found for the selected student.")
        raw = self.db.get_questions_by_ids(assessment["question_ids"], student_id)
        return [QuestionModel.model_validate(item) for item in raw]

    def get_active_question_for_student(
        self, assessment_id: int, student_id: int
    ) -> Optional[Dict[str, Any]]:
        """Return ONLY sanitized student view of the current question (protects diagnostic answers!)."""
        assessment = self.db.get_assessment(assessment_id, student_id)
        if assessment is None:
            raise NotFoundError("Assessment not found.")
        q_ids: List[str] = assessment["question_ids"]
        idx = int(assessment["current_question_index"])
        if idx < 0 or idx >= len(q_ids):
            return None

        raw_q = self.db.get_question(q_ids[idx], student_id)
        if raw_q is None:
            return None
        qm = QuestionModel.model_validate(raw_q)
        is_diagnostic = assessment["mode"] == "Diagnostic Assessment"
        return qm.to_student_view(is_diagnostic=is_diagnostic)

    def submit_answer(
        self,
        assessment_id: int,
        student_id: int,
        question_id: str,
        student_answer: str,
        hint_used: bool = False,
        time_taken_seconds: float = 0.0,
        elapsed_seconds: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Evaluate and persist a submitted answer, preventing duplicate submissions in Diagnostic mode."""
        assessment = self.db.get_assessment(assessment_id, student_id)
        if assessment is None:
            raise NotFoundError("Assessment not found.")
        if assessment["status"] == ASSESSMENT_STATUS_COMPLETED:
            raise ValidationError("This assessment has already been completed.")
        if question_id not in assessment["question_ids"]:
            raise ValidationError("Question does not belong to this assessment.")

        is_diagnostic = assessment["mode"] == "Diagnostic Assessment"
        existing = self.db.get_assessment_answer(assessment_id, student_id, question_id)

        if is_diagnostic and existing is not None:
            raise DuplicateSubmissionError(
                "This diagnostic question has already been submitted."
            )

        # In Practice Quiz mode, prevent duplicate submission once already answered correctly
        if not is_diagnostic and existing is not None and existing["is_correct"]:
            raise DuplicateSubmissionError(
                "You have already answered this practice question correctly."
            )

        raw_q = self.db.get_question(question_id, student_id)
        if raw_q is None:
            raise NotFoundError("Question record could not be found.")
        qm = QuestionModel.model_validate(raw_q)

        student = self.db.get_student(student_id)
        grade_level = str(student.get("grade_level", "Grade 8")) if student else "Grade 8"
        allow_llm = bool(student and student.get("ai_consent_granted"))

        eval_res: AnswerEvaluationResult = self.evaluator.evaluate(
            question=qm,
            student_answer=student_answer,
            grade_level=grade_level,
            allow_llm_rubric=allow_llm,
        )

        is_retry = existing is not None and not existing.get("is_skipped", False)
        attempt_num = (int(existing["attempt_count"]) + 1) if is_retry else 1
        effective_hint = False if is_diagnostic else (
            bool(hint_used) or (bool(existing["hint_used"]) if existing else False)
        )

        # Strictly distinguish independent correctness from hinted/retry correctness!
        independent_ok = bool(eval_res.is_correct) and not effective_hint and attempt_num == 1

        saved_ans = self.db.save_assessment_answer_and_attempt(
            {
                "assessment_id": assessment_id,
                "student_id": student_id,
                "question_id": question_id,
                "student_answer": student_answer.strip(),
                "correct_answer": qm.correct_answer,
                "is_correct": eval_res.is_correct,
                "is_skipped": False,
                "partial_credit": eval_res.partial_credit,
                "attempt_count": attempt_num,
                "independent_correct": independent_ok,
                "hint_used": effective_hint,
                "time_taken_seconds": float(time_taken_seconds),
                "topic_id": qm.topic_id,
                "difficulty_level": qm.difficulty_level,
                "evaluation_method": eval_res.evaluation_method,
                "evaluation_confidence": eval_res.evaluation_confidence,
                "needs_review": eval_res.needs_review,
                "feedback": eval_res.feedback,
                "detected_error_hint": eval_res.detected_error_hint,
            },
            is_retry=is_retry,
        )

        updates: Dict[str, Any] = {"status": ASSESSMENT_STATUS_IN_PROGRESS}
        if elapsed_seconds is not None:
            updates["elapsed_seconds"] = max(
                int(assessment["elapsed_seconds"]), int(elapsed_seconds)
            )

        # In Diagnostic mode, automatically advance to next question
        if is_diagnostic:
            cur_idx = int(assessment["current_question_index"])
            if cur_idx < len(assessment["question_ids"]):
                updates["current_question_index"] = cur_idx + 1

        updated_assessment = self.db.update_assessment_state(
            assessment_id, student_id, updates
        )

        # Protect diagnostic answers: never return correctness or explanation during active diagnostic!
        if is_diagnostic:
            return {
                "mode": assessment["mode"],
                "submitted": True,
                "assessment": updated_assessment,
                "is_complete_ready": int(updated_assessment["current_question_index"])
                >= len(updated_assessment["question_ids"]),
            }

        return {
            "mode": assessment["mode"],
            "submitted": True,
            "is_correct": eval_res.is_correct,
            "independent_correct": independent_ok,
            "partial_credit": eval_res.partial_credit,
            "feedback": eval_res.feedback,
            "explanation": qm.explanation,
            "step_by_step_solution": qm.step_by_step_solution,
            "attempt_count": attempt_num,
            "needs_review": eval_res.needs_review,
            "answer_record": saved_ans,
            "assessment": updated_assessment,
        }

    def skip_question(
        self,
        assessment_id: int,
        student_id: int,
        question_id: str,
        time_taken_seconds: float = 0.0,
        elapsed_seconds: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Record a skipped question and advance to the next question."""
        assessment = self.db.get_assessment(assessment_id, student_id)
        if assessment is None:
            raise NotFoundError("Assessment not found.")
        if assessment["status"] == ASSESSMENT_STATUS_COMPLETED:
            raise ValidationError("This assessment has already been completed.")

        raw_q = self.db.get_question(question_id, student_id)
        if raw_q is None:
            raise NotFoundError("Question not found.")
        qm = QuestionModel.model_validate(raw_q)

        existing = self.db.get_assessment_answer(assessment_id, student_id, question_id)
        if existing is None:
            self.db.save_assessment_answer_and_attempt(
                {
                    "assessment_id": assessment_id,
                    "student_id": student_id,
                    "question_id": question_id,
                    "student_answer": "",
                    "correct_answer": qm.correct_answer,
                    "is_correct": False,
                    "is_skipped": True,
                    "partial_credit": 0.0,
                    "attempt_count": 0,
                    "independent_correct": False,
                    "hint_used": False,
                    "time_taken_seconds": float(time_taken_seconds),
                    "topic_id": qm.topic_id,
                    "difficulty_level": qm.difficulty_level,
                    "evaluation_method": "skipped",
                    "evaluation_confidence": 1.0,
                }
            )

        cur_idx = int(assessment["current_question_index"])
        updates: Dict[str, Any] = {
            "status": ASSESSMENT_STATUS_IN_PROGRESS,
            "current_question_index": min(len(assessment["question_ids"]), cur_idx + 1),
        }
        if elapsed_seconds is not None:
            updates["elapsed_seconds"] = max(
                int(assessment["elapsed_seconds"]), int(elapsed_seconds)
            )
        return self.db.update_assessment_state(assessment_id, student_id, updates) or assessment

    def advance_practice_question(
        self, assessment_id: int, student_id: int, elapsed_seconds: Optional[int] = None
    ) -> Dict[str, Any]:
        """Move to the next question in Practice Quiz mode."""
        assessment = self.db.get_assessment(assessment_id, student_id)
        if assessment is None:
            raise NotFoundError("Assessment not found.")
        cur_idx = int(assessment["current_question_index"])
        updates: Dict[str, Any] = {
            "current_question_index": min(len(assessment["question_ids"]), cur_idx + 1)
        }
        if elapsed_seconds is not None:
            updates["elapsed_seconds"] = max(
                int(assessment["elapsed_seconds"]), int(elapsed_seconds)
            )
        return self.db.update_assessment_state(assessment_id, student_id, updates) or assessment

    def pause_assessment(
        self, assessment_id: int, student_id: int, elapsed_seconds: int = 0
    ) -> Dict[str, Any]:
        """Pause an active assessment and persist elapsed time + current index."""
        assessment = self.db.get_assessment(assessment_id, student_id)
        if assessment is None:
            raise NotFoundError("Assessment not found.")
        if assessment["status"] == ASSESSMENT_STATUS_COMPLETED:
            return assessment
        return (
            self.db.update_assessment_state(
                assessment_id,
                student_id,
                {
                    "status": ASSESSMENT_STATUS_PAUSED,
                    "paused_at": _utc_now_iso(),
                    "elapsed_seconds": max(
                        int(assessment["elapsed_seconds"]), int(elapsed_seconds)
                    ),
                },
            )
            or assessment
        )

    def resume_assessment(self, assessment_id: int, student_id: int) -> Dict[str, Any]:
        """Resume a paused or in-progress assessment exactly where the student left off."""
        assessment = self.db.get_assessment(assessment_id, student_id)
        if assessment is None:
            raise NotFoundError("Assessment not found.")
        if assessment["status"] == ASSESSMENT_STATUS_COMPLETED:
            return assessment
        return (
            self.db.update_assessment_state(
                assessment_id,
                student_id,
                {"status": ASSESSMENT_STATUS_IN_PROGRESS, "paused_at": ""},
            )
            or assessment
        )

    def request_similar_practice_question(
        self, assessment_id: int, student_id: int, question_id: str
    ) -> QuestionModel:
        """Generate a fresh similar question in Practice Quiz mode and insert it next in the session."""
        assessment = self.db.get_assessment(assessment_id, student_id)
        if assessment is None:
            raise NotFoundError("Assessment not found.")
        if assessment["mode"] != "Practice Quiz":
            raise ValidationError("Similar question generation is available in Practice Quiz mode.")

        student = self.db.get_student(student_id)
        if student is None:
            raise NotFoundError("Student profile not found.")
        curriculum = self.db.get_curriculum_analysis(student_id, assessment["subject"])
        if curriculum is None:
            raise NotFoundError("Curriculum not found for this subject.")

        raw_q = self.db.get_question(question_id, student_id)
        if raw_q is None:
            raise NotFoundError("Original question not found.")
        orig = QuestionModel.model_validate(raw_q)

        existing_qs = self.get_assessment_questions(assessment_id, student_id)
        similar = self.generator.generate_similar_question(
            student=student,
            curriculum=curriculum,
            original_question=orig,
            avoid_texts=[q.question_text for q in existing_qs],
        )

        # Append similar question right after current index so the student can practice immediately
        q_ids = list(assessment["question_ids"])
        insert_pos = min(len(q_ids), int(assessment["current_question_index"]) + 1)
        q_ids.insert(insert_pos, similar.question_id)
        self.db.increment_question_usage([similar.question_id], student_id)
        self.db.update_assessment_state(
            assessment_id,
            student_id,
            {
                "question_ids": q_ids,
                "current_question_index": insert_pos,
            },
        )
        return similar

    def complete_assessment(
        self,
        assessment_id: int,
        student_id: int,
        elapsed_seconds: Optional[int] = None,
        use_llm_mistake_analysis: bool = True,
    ) -> Dict[str, Any]:
        """Finalize assessment, compute mastery & mistake analysis, and store results persistently."""
        assessment = self.db.get_assessment(assessment_id, student_id)
        if assessment is None:
            raise NotFoundError("Assessment not found.")
        if assessment["status"] == ASSESSMENT_STATUS_COMPLETED:
            return self.get_assessment_results(assessment_id, student_id)

        student = self.db.get_student(student_id)
        if student is None:
            raise NotFoundError("Student profile not found.")

        curriculum = self.db.get_curriculum_analysis(student_id, assessment["subject"])
        questions = self.get_assessment_questions(assessment_id, student_id)
        q_by_id = {q.question_id: q for q in questions}
        answers = self.db.list_assessment_answers(assessment_id, student_id)
        answered_ids = {a["question_id"] for a in answers}

        # Mark any remaining unanswered questions as skipped upon explicit finish
        for q in questions:
            if q.question_id not in answered_ids:
                self.db.save_assessment_answer_and_attempt(
                    {
                        "assessment_id": assessment_id,
                        "student_id": student_id,
                        "question_id": q.question_id,
                        "student_answer": "",
                        "correct_answer": q.correct_answer,
                        "is_correct": False,
                        "is_skipped": True,
                        "partial_credit": 0.0,
                        "attempt_count": 0,
                        "independent_correct": False,
                        "hint_used": False,
                        "time_taken_seconds": 0.0,
                        "topic_id": q.topic_id,
                        "difficulty_level": q.difficulty_level,
                        "evaluation_method": "skipped",
                        "evaluation_confidence": 1.0,
                    }
                )

        answers = self.db.list_assessment_answers(assessment_id, student_id)
        total_q = len(questions)
        is_diagnostic = assessment["mode"] == "Diagnostic Assessment"

        correct_count = sum(
            1
            for a in answers
            if not a["is_skipped"]
            and (a["independent_correct"] if is_diagnostic else a["is_correct"])
        )
        skipped_count = sum(1 for a in answers if a["is_skipped"])
        incorrect_count = max(0, total_q - correct_count - skipped_count)
        score_pct = round((correct_count / float(total_q)) * 100.0, 1) if total_q > 0 else 0.0

        # Topic mastery scoring (strictly independent answers)
        mastery_records = self.mastery_service.compute_topic_mastery(
            student_id=student_id,
            subject=assessment["subject"],
            curriculum=curriculum,
            questions_by_id=q_by_id,
            answers=answers,
        )
        # Update persistent topic mastery table after Diagnostic Assessments
        if is_diagnostic:
            self.db.save_topic_mastery_records(
                [m.model_dump() for m in mastery_records],
                assessment_id=assessment_id,
            )

        # Batched mistake analysis
        mistakes, pattern_summary = self.mistake_service.analyze_incorrect_answers(
            student=student,
            subject=assessment["subject"],
            questions_by_id=q_by_id,
            answers=answers,
            use_llm=use_llm_mistake_analysis,
        )
        self.db.save_mistake_analyses(
            assessment_id, student_id, [m.model_dump() for m in mistakes]
        )

        # Prioritized learning recommendations
        recommendations = self.recommendation_service.generate_recommendations(
            curriculum=curriculum,
            mastery_records=mastery_records,
            mistakes=mistakes,
            pattern_summary=pattern_summary,
        )

        unit_performance = self.mastery_service.compute_unit_performance(q_by_id, answers)
        final_elapsed = (
            max(int(assessment["elapsed_seconds"]), int(elapsed_seconds))
            if elapsed_seconds is not None
            else int(assessment["elapsed_seconds"])
        )

        summary_payload = {
            "total_questions": total_q,
            "correct_count": correct_count,
            "incorrect_count": incorrect_count,
            "skipped_count": skipped_count,
            "score_percentage": score_pct,
            "topics_assessed": sum(
                1 for m in mastery_records if m.mastery_category != MASTERY_NOT_ASSESSED
            ),
            "topics_needing_practice": sum(
                1
                for m in mastery_records
                if m.mastery_category
                in (MASTERY_NEEDS_FOUNDATION, MASTERY_NEEDS_PRACTICE, MASTERY_DEVELOPING)
            ),
            "pattern_summary": pattern_summary,
            "topic_mastery": [m.model_dump() for m in mastery_records],
            "unit_performance": unit_performance,
        }

        self.db.update_assessment_state(
            assessment_id,
            student_id,
            {
                "status": ASSESSMENT_STATUS_COMPLETED,
                "current_question_index": total_q,
                "elapsed_seconds": final_elapsed,
                "score_percentage": score_pct,
                "correct_count": correct_count,
                "incorrect_count": incorrect_count,
                "skipped_count": skipped_count,
                "summary": summary_payload,
                "recommendations": [r.model_dump() for r in recommendations],
                "completed_at": _utc_now_iso(),
            },
        )
        return self.get_assessment_results(assessment_id, student_id)

    def get_assessment_results(
        self, assessment_id: int, student_id: int
    ) -> Dict[str, Any]:
        """Load complete results, mastery groups, mistakes, and recommendations for a completed assessment."""
        assessment = self.db.get_assessment(assessment_id, student_id)
        if assessment is None:
            raise NotFoundError("Assessment not found for the selected student.")

        questions = self.get_assessment_questions(assessment_id, student_id)
        q_by_id = {q.question_id: q for q in questions}
        answers = self.db.list_assessment_answers(assessment_id, student_id)
        mistakes = self.db.list_mistake_analyses(assessment_id, student_id)
        mistakes_by_qid = {m["question_id"]: m for m in mistakes}

        # Group topics into the 6 requested results buckets
        mastery_list = assessment.get("summary", {}).get("topic_mastery", [])
        grouped_topics: Dict[str, List[Dict[str, Any]]] = {
            MASTERY_STRONG: [],
            "Needs Revision": [],  # Developing band maps cleanly to Needs Revision
            MASTERY_NEEDS_PRACTICE: [],
            MASTERY_NEEDS_FOUNDATION: [],
            MASTERY_NOT_ENOUGH_EVIDENCE: [],
            MASTERY_NOT_ASSESSED: [],
        }
        for rec in mastery_list:
            cat = rec.get("mastery_category", MASTERY_NOT_ASSESSED)
            if cat == MASTERY_DEVELOPING:
                grouped_topics["Needs Revision"].append(rec)
            elif cat in grouped_topics:
                grouped_topics[cat].append(rec)
            else:
                grouped_topics[MASTERY_NOT_ASSESSED].append(rec)

        # Build detailed incorrect answer review list
        incorrect_items: List[Dict[str, Any]] = []
        for ans in answers:
            if not ans["is_correct"] and not ans["is_skipped"]:
                qm = q_by_id.get(ans["question_id"])
                if qm is None:
                    continue
                incorrect_items.append(
                    {
                        "question": qm,
                        "answer": ans,
                        "mistake": mistakes_by_qid.get(ans["question_id"]),
                    }
                )

        return {
            "assessment": assessment,
            "questions": questions,
            "answers": answers,
            "mistakes": mistakes,
            "grouped_topics": grouped_topics,
            "incorrect_items": incorrect_items,
            "recommendations": assessment.get("recommendations", []),
        }
