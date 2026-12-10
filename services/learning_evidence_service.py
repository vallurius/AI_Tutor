"""Learning evidence tracking and honest lesson summary builder (Phase 4 -> Phase 5 bridge)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from database.db_manager import DatabaseManager
from models.tutor_models import LessonRecommendation, LessonSummaryModel


class LearningEvidenceService:
    """Tracks independent vs. hinted vs. solution-viewed practice evidence during tutoring."""

    def __init__(self, db_manager: DatabaseManager) -> None:
        self.db = db_manager

    def record_attempt(
        self,
        student_id: int,
        session_id: int,
        subject: str,
        unit_id: str,
        topic_id: str,
        topic_name: str,
        question_id: str,
        question_text: str,
        question_type: str,
        student_answer: str,
        correct_answer: str,
        is_correct: bool,
        hint_used: bool,
        solution_viewed: bool,
        attempt_number: int = 1,
        evaluation_method: str = "deterministic",
        misconception_note: str = "",
    ) -> Dict[str, Any]:
        """Store practice attempt strictly separating independent success from supported success."""
        # An answer is independently correct ONLY if solved right on attempt 1 without hints or solution
        independent_ok = bool(
            is_correct and (not hint_used) and (not solution_viewed) and int(attempt_number) == 1
        )
        return self.db.record_learning_evidence(
            student_id=student_id,
            session_id=session_id,
            subject=subject,
            unit_id=unit_id,
            topic_id=topic_id,
            topic_name=topic_name,
            question_id=question_id,
            question_text=question_text,
            question_type=question_type,
            student_answer=student_answer,
            correct_answer=correct_answer,
            is_correct=is_correct,
            independent_correct=independent_ok,
            hint_used=hint_used,
            solution_viewed=solution_viewed,
            attempt_number=attempt_number,
            evaluation_method=evaluation_method,
            misconception_note=misconception_note,
        )

    def get_session_evidence(
        self, student_id: int, session_id: int
    ) -> List[Dict[str, Any]]:
        return self.db.list_learning_evidence(student_id=student_id, session_id=session_id)

    def has_practice_evidence_to_advance(
        self, student_id: int, session_id: int
    ) -> Dict[str, Any]:
        """Verify actual practice evidence rather than advancing solely on 'I Understand' clicks."""
        records = self.get_session_evidence(student_id, session_id)
        total = len(records)
        indep = sum(1 for r in records if r["independent_correct"])
        supported = sum(
            1 for r in records if r["is_correct"] and not r["independent_correct"]
        )
        incorrect = sum(1 for r in records if not r["is_correct"])
        return {
            "total_attempts": total,
            "independent_correct": indep,
            "supported_correct": supported,
            "incorrect": incorrect,
            "ready_to_complete": indep >= 1 or (total >= 2 and (indep + supported) >= 1),
            "needs_independent_check": indep == 0,
        }

    def build_lesson_summary(
        self,
        student_id: int,
        session: Dict[str, Any],
        recommended_next: Optional[LessonRecommendation] = None,
    ) -> LessonSummaryModel:
        """Build an encouraging, evidence-honest LessonSummaryModel (never over-claiming mastery)."""
        records = self.get_session_evidence(student_id, session["id"])
        attempted = len(records)
        indep = sum(1 for r in records if r["independent_correct"])
        hinted = sum(
            1
            for r in records
            if r["is_correct"] and r["hint_used"] and not r["independent_correct"]
        )
        sol_viewed = sum(1 for r in records if r["solution_viewed"])
        incorrect = sum(1 for r in records if not r["is_correct"])

        needs_practice: List[str] = []
        for r in records:
            if not r["independent_correct"]:
                note = r.get("misconception_note") or f"Independent practice on {session['topic_name']}"
                if note not in needs_practice:
                    needs_practice.append(note)

        # Honest evidence messaging — never claim full mastery from 1-2 lesson questions
        if attempted == 0:
            evidence_note = (
                "You reviewed the lesson concepts! Try a quick practice quiz next so we can verify "
                "your independent understanding."
            )
        elif indep >= 2 and incorrect == 0:
            evidence_note = (
                f"Great work solving {indep} practice question(s) independently! "
                "This is strong early progress — a follow-up practice check later will confirm lasting mastery."
            )
        elif indep >= 1:
            evidence_note = (
                f"You solved {indep} question(s) independently and worked through {attempted} total attempt(s). "
                "A little more independent practice will solidify this topic even further."
            )
        else:
            evidence_note = (
                "You made solid progress with guided support and hints! "
                "Try 2–3 independent practice questions next to build confidence without hints."
            )

        concepts = list(session.get("concepts_covered") or [])
        if not concepts:
            concepts = [session["topic_name"]]

        return LessonSummaryModel(
            session_id=session["id"],
            subject=session["subject"],
            unit_name=session.get("unit_name") or "",
            topic_id=session["topic_id"],
            topic_name=session["topic_name"],
            concepts_learned=concepts,
            questions_attempted=attempted,
            independently_correct=indep,
            hinted_correct=hinted,
            solution_viewed_count=sol_viewed,
            incorrect_count=incorrect,
            concepts_needing_practice=needs_practice[:4],
            time_spent_seconds=int(session.get("study_seconds") or 0),
            strategies_used=list(session.get("strategies_attempted") or []),
            evidence_note=evidence_note,
            recommended_next_topic=recommended_next,
        )
