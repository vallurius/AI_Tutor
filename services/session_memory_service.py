"""Persistent SQLite learning session memory with compact rolling LLM summaries."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from config import (
    TUTOR_SESSION_STATUS_ACTIVE,
    TUTOR_SESSION_STATUS_COMPLETED,
    TUTOR_SESSION_STATUS_ON_BREAK,
    TUTOR_SESSION_STATUS_PAUSED,
    TUTOR_STATE_LESSON_COMPLETED,
    TUTOR_STATE_SESSION_PAUSED,
    TUTOR_STATE_TOPIC_SELECTED,
)
from database.db_manager import DatabaseManager
from services.student_service import NotFoundError


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class SessionMemoryService:
    """Persists tutor sessions, chronological conversation history, and compact LLM context summaries."""

    def __init__(self, db_manager: DatabaseManager) -> None:
        self.db = db_manager

    def create_session(
        self,
        student_id: int,
        subject: str,
        unit_id: str,
        unit_name: str,
        topic_id: str,
        topic_name: str,
        current_objective: str = "",
        break_duration_minutes: int = 10,
    ) -> Dict[str, Any]:
        return self.db.create_tutor_session(
            student_id=student_id,
            subject=subject,
            unit_id=unit_id,
            unit_name=unit_name,
            topic_id=topic_id,
            topic_name=topic_name,
            current_objective=current_objective,
            teaching_stage=TUTOR_STATE_TOPIC_SELECTED,
            break_duration_minutes=break_duration_minutes,
        )

    def get_session(self, session_id: int, student_id: int) -> Dict[str, Any]:
        sess = self.db.get_tutor_session(session_id, student_id)
        if sess is None:
            raise NotFoundError("Learning session not found for this student.")
        return sess

    def find_resumable_session(
        self,
        student_id: int,
        subject: Optional[str] = None,
        topic_id: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        return self.db.find_resumable_tutor_session(
            student_id=student_id,
            subject=subject,
            topic_id=topic_id,
        )

    def list_sessions(
        self,
        student_id: int,
        subject: Optional[str] = None,
        status: Optional[str] = None,
        limit: int = 20,
    ) -> List[Dict[str, Any]]:
        return self.db.list_tutor_sessions(
            student_id=student_id,
            subject=subject,
            status=status,
            limit=limit,
        )

    def list_messages(self, session_id: int, student_id: int) -> List[Dict[str, Any]]:
        return self.db.list_tutor_messages(session_id, student_id)

    def append_student_message(
        self,
        session_id: int,
        student_id: int,
        content: str,
        teaching_stage: str = "",
        message_type: str = "student_question",
    ) -> Dict[str, Any]:
        msg = self.db.add_tutor_message(
            session_id=session_id,
            student_id=student_id,
            role="student",
            content=content,
            message_type=message_type,
            teaching_stage=teaching_stage,
        )
        self._refresh_compact_summary(session_id, student_id)
        return msg

    def append_tutor_message(
        self,
        session_id: int,
        student_id: int,
        content: str,
        message_type: str,
        teaching_stage: str,
        teaching_strategy: str = "",
        structured_payload: Optional[Dict[str, Any]] = None,
        concept_label: str = "",
    ) -> Dict[str, Any]:
        sess = self.get_session(session_id, student_id)
        msg = self.db.add_tutor_message(
            session_id=session_id,
            student_id=student_id,
            role="tutor",
            content=content,
            message_type=message_type,
            teaching_stage=teaching_stage,
            teaching_strategy=teaching_strategy,
            structured_payload=structured_payload,
        )

        strategies = list(sess.get("strategies_attempted") or [])
        if teaching_strategy and (not strategies or strategies[-1] != teaching_strategy):
            strategies.append(teaching_strategy)

        concepts = list(sess.get("concepts_covered") or [])
        if concept_label and concept_label not in concepts:
            concepts.append(concept_label)

        self.db.update_tutor_session(
            session_id=session_id,
            student_id=student_id,
            strategies_attempted=strategies[-12:],
            concepts_covered=concepts[-12:],
        )
        self._refresh_compact_summary(session_id, student_id)
        return msg

    def update_state(
        self,
        session_id: int,
        student_id: int,
        **fields: Any,
    ) -> Dict[str, Any]:
        updated = self.db.update_tutor_session(session_id, student_id, **fields)
        if updated is None:
            raise NotFoundError("Learning session not found for this student.")
        return updated

    def pause_session(
        self,
        session_id: int,
        student_id: int,
        study_seconds: Optional[int] = None,
    ) -> Dict[str, Any]:
        sess = self.get_session(session_id, student_id)
        updates: Dict[str, Any] = {
            "session_status": TUTOR_SESSION_STATUS_PAUSED,
            "recommended_next_action": sess["teaching_stage"],
            "teaching_stage": TUTOR_STATE_SESSION_PAUSED,
        }
        if study_seconds is not None:
            updates["study_seconds"] = max(int(sess["study_seconds"]), int(study_seconds))
        return self.update_state(session_id, student_id, **updates)

    def resume_session(self, session_id: int, student_id: int) -> Dict[str, Any]:
        sess = self.get_session(session_id, student_id)
        prior_stage = sess.get("recommended_next_action") or TUTOR_STATE_TOPIC_SELECTED
        restored_stage = (
            prior_stage
            if sess["teaching_stage"] == TUTOR_STATE_SESSION_PAUSED
            else sess["teaching_stage"]
        )
        return self.update_state(
            session_id,
            student_id,
            session_status=TUTOR_SESSION_STATUS_ACTIVE,
            teaching_stage=restored_stage,
            break_started_at="",
        )

    def start_break(
        self,
        session_id: int,
        student_id: int,
        break_duration_minutes: int,
        study_seconds: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Begin a study break while preserving exact teaching stage and active question context."""
        sess = self.get_session(session_id, student_id)
        updates: Dict[str, Any] = {
            "session_status": TUTOR_SESSION_STATUS_ON_BREAK,
            "break_started_at": _utc_now_iso(),
            "break_duration_minutes": max(1, int(break_duration_minutes)),
        }
        if study_seconds is not None:
            updates["study_seconds"] = max(int(sess["study_seconds"]), int(study_seconds))
        return self.update_state(session_id, student_id, **updates)

    def end_break(self, session_id: int, student_id: int) -> Dict[str, Any]:
        """Return seamlessly to the preserved lesson stage and active question."""
        return self.update_state(
            session_id,
            student_id,
            session_status=TUTOR_SESSION_STATUS_ACTIVE,
            break_started_at="",
        )

    def extend_break(
        self, session_id: int, student_id: int, extra_minutes: int = 5
    ) -> Dict[str, Any]:
        sess = self.get_session(session_id, student_id)
        new_dur = min(60, int(sess.get("break_duration_minutes", 10)) + int(extra_minutes))
        return self.update_state(
            session_id,
            student_id,
            break_duration_minutes=new_dur,
        )

    def mark_completed(
        self,
        session_id: int,
        student_id: int,
        study_seconds: Optional[int] = None,
    ) -> Dict[str, Any]:
        sess = self.get_session(session_id, student_id)
        updates: Dict[str, Any] = {
            "session_status": TUTOR_SESSION_STATUS_COMPLETED,
            "teaching_stage": TUTOR_STATE_LESSON_COMPLETED,
            "completed_at": _utc_now_iso(),
            "active_question": None,
        }
        if study_seconds is not None:
            updates["study_seconds"] = max(int(sess["study_seconds"]), int(study_seconds))
        return self.update_state(session_id, student_id, **updates)

    def build_compact_context(
        self, session_id: int, student_id: int
    ) -> Dict[str, Any]:
        """Return a token-efficient rolling session snapshot instead of sending full raw chat history."""
        sess = self.get_session(session_id, student_id)
        messages = self.list_messages(session_id, student_id)
        recent_student_qs = [
            m["content"][:180]
            for m in messages
            if m["role"] == "student"
        ][-4:]
        recent_tutor_points = [
            (m.get("structured", {}).get("title") or m["content"][:160])
            for m in messages
            if m["role"] == "tutor"
        ][-3:]
        return {
            "teaching_stage": sess["teaching_stage"],
            "current_objective": sess["current_objective"],
            "strategies_attempted": sess["strategies_attempted"][-6:],
            "concepts_covered": sess["concepts_covered"][-6:],
            "compact_summary": sess["compact_summary"][:900],
            "recent_student_questions": recent_student_qs,
            "recent_tutor_points": recent_tutor_points,
        }

    def _refresh_compact_summary(self, session_id: int, student_id: int) -> None:
        """Build a concise <= 800-char local summary of session progress (zero LLM calls)."""
        sess = self.db.get_tutor_session(session_id, student_id)
        if sess is None:
            return
        msgs = self.db.list_tutor_messages(session_id, student_id)
        parts: List[str] = [
            f"Topic: {sess['topic_name']} ({sess['subject']}). Stage: {sess['teaching_stage']}."
        ]
        if sess["concepts_covered"]:
            parts.append("Covered: " + ", ".join(sess["concepts_covered"][-5:]) + ".")
        if sess["strategies_attempted"]:
            parts.append("Strategies tried: " + ", ".join(sess["strategies_attempted"][-4:]) + ".")
        student_qs = [m["content"][:100] for m in msgs if m["role"] == "student"][-2:]
        if student_qs:
            parts.append("Recent student inputs: " + " | ".join(student_qs))
        summary = " ".join(parts)[:800]
        self.db.update_tutor_session(
            session_id=session_id,
            student_id=student_id,
            compact_summary=summary,
        )
