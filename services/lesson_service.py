"""Personalized learning entry point and topic recommendation engine for Phase 4."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from config import (
    MASTERY_DEVELOPING,
    MASTERY_NEEDS_FOUNDATION,
    MASTERY_NEEDS_PRACTICE,
    MASTERY_NOT_ASSESSED,
    MASTERY_NOT_ENOUGH_EVIDENCE,
    MASTERY_STRONG,
)
from database.db_manager import DatabaseManager
from models.curriculum_models import CurriculumAnalysisModel, TopicModel, UnitModel
from models.tutor_models import LessonRecommendation
from services.curriculum_service import CurriculumService
from services.session_memory_service import SessionMemoryService


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


class LessonService:
    """Recommends the next optimal topic from diagnostics, prerequisites, curriculum, and active sessions."""

    def __init__(
        self,
        db_manager: DatabaseManager,
        curriculum_service: CurriculumService,
        memory_service: SessionMemoryService,
    ) -> None:
        self.db = db_manager
        self.curriculum_service = curriculum_service
        self.memory = memory_service

    def list_learnable_subjects(self, student_id: int) -> List[str]:
        """Return subjects that have an analyzed curriculum with at least one active topic."""
        summaries = self.curriculum_service.list_curriculum_summaries(student_id)
        return [s["subject"] for s in summaries if int(s.get("topic_count") or 0) > 0]

    def get_topic_lookup(
        self, student_id: int, subject: str
    ) -> Tuple[Optional[CurriculumAnalysisModel], Dict[str, Tuple[UnitModel, TopicModel]]]:
        """Load approved curriculum and map topic_id -> (UnitModel, TopicModel)."""
        curr = self.curriculum_service.get_curriculum(student_id, subject)
        lookup: Dict[str, Tuple[UnitModel, TopicModel]] = {}
        if curr is not None:
            for unit in curr.units:
                for topic in unit.topics:
                    if not topic.outside_exam_syllabus:
                        lookup[topic.topic_id] = (unit, topic)
        return curr, lookup

    def get_prior_mistakes_for_topic(
        self, student_id: int, subject: str, topic_id: str, topic_name: str
    ) -> List[str]:
        """Collect concise mistake notes from Phase 3 assessments & Phase 4 evidence for a topic."""
        notes: List[str] = []
        assessments = self.db.list_assessments(student_id, subject=subject, status="completed")
        for a in assessments[:3]:
            for m in self.db.list_mistake_analyses(a["id"], student_id):
                if m.get("topic_id") == topic_id or _norm(m.get("topic_name", "")) == _norm(topic_name):
                    txt = f"{m['mistake_category']}: {m.get('relevant_concept') or m.get('explanation', '')[:120]}"
                    if txt not in notes:
                        notes.append(txt)
        for ev in self.db.list_learning_evidence(student_id, subject=subject, topic_id=topic_id)[-5:]:
            if not ev["is_correct"] and ev.get("misconception_note"):
                if ev["misconception_note"] not in notes:
                    notes.append(ev["misconception_note"])
        return notes[:4]

    def get_recommended_next_topic(
        self,
        student_id: int,
        subject: Optional[str] = None,
        exclude_topic_id: Optional[str] = None,
    ) -> Optional[LessonRecommendation]:
        """Select the highest-priority topic honoring resumable sessions, prerequisites, and diagnostic gaps."""
        # 1. Resume an unfinished learning session first if not explicitly moving past it
        if exclude_topic_id is None:
            resumable = self.memory.find_resumable_session(student_id, subject=subject)
            if resumable is not None:
                return LessonRecommendation(
                    subject=resumable["subject"],
                    unit_id=resumable.get("unit_id", ""),
                    unit_name=resumable.get("unit_name", ""),
                    topic_id=resumable["topic_id"],
                    topic_name=resumable["topic_name"],
                    reason="Pick up right where you left off in your saved lesson.",
                    priority_tag="Resume Lesson",
                    has_active_session=True,
                    active_session_id=resumable["id"],
                )

        subjects = [subject] if subject else self.list_learnable_subjects(student_id)
        if not subjects:
            return None

        best_candidate: Optional[Tuple[int, int, LessonRecommendation]] = None

        for subj in subjects:
            curr, lookup = self.get_topic_lookup(student_id, subj)
            if curr is None or not lookup:
                continue

            # Latest diagnostic mastery records by topic_id and normalized topic name
            mastery_rows = self.db.list_topic_mastery(student_id, subj)
            by_tid = {m["topic_id"]: m for m in mastery_rows}
            by_name = {_norm(m["topic_name"]): m for m in mastery_rows}
            topic_by_name = {_norm(t.name): (u, t) for u, t in lookup.values()}

            # Completed tutor sessions so we don't keep recommending the exact topic just finished
            completed_sessions = self.memory.list_sessions(
                student_id, subject=subj, status="completed", limit=20
            )
            completed_tids = {s["topic_id"] for s in completed_sessions}

            band_priority = {
                MASTERY_NEEDS_FOUNDATION: 1,
                MASTERY_NEEDS_PRACTICE: 2,
                MASTERY_DEVELOPING: 3,
                MASTERY_NOT_ENOUGH_EVIDENCE: 4,
                MASTERY_NOT_ASSESSED: 5,
                MASTERY_STRONG: 9,
            }

            for unit, topic in lookup.values():
                if exclude_topic_id and topic.topic_id == exclude_topic_id:
                    continue

                m_rec = by_tid.get(topic.topic_id)
                cat = m_rec["mastery_category"] if m_rec else MASTERY_NOT_ASSESSED

                # Skip topics already showing Strong Understanding unless nothing else exists
                if cat == MASTERY_STRONG:
                    rank = 90
                    tag = "Challenge / Review"
                    reason = "You showed strong understanding here — review anytime or try challenge problems."
                else:
                    # Check if a foundational prerequisite inside this curriculum needs work first!
                    prereq_target = None
                    for prereq in topic.prerequisites:
                        p_norm = _norm(prereq.name)
                        if p_norm in topic_by_name:
                            pu, pt = topic_by_name[p_norm]
                            if exclude_topic_id and pt.topic_id == exclude_topic_id:
                                continue
                            pm = by_name.get(p_norm)
                            p_cat = pm["mastery_category"] if pm else MASTERY_NOT_ASSESSED
                            if p_cat != MASTERY_STRONG and pt.topic_id not in completed_tids:
                                prereq_target = (pu, pt, p_cat)
                                break

                    if prereq_target is not None and cat in (
                        MASTERY_NEEDS_FOUNDATION,
                        MASTERY_NEEDS_PRACTICE,
                    ):
                        pu, pt, _ = prereq_target
                        rec = LessonRecommendation(
                            subject=subj,
                            unit_id=pu.unit_id,
                            unit_name=pu.name,
                            topic_id=pt.topic_id,
                            topic_name=pt.name,
                            reason=f"Foundational prerequisite before tackling '{topic.name}'.",
                            priority_tag="Prerequisite First",
                        )
                        cand_key = (0, pt.suggested_learning_order)
                        if best_candidate is None or cand_key < (best_candidate[0], best_candidate[1]):
                            best_candidate = (cand_key[0], cand_key[1], rec)
                        continue

                    base_rank = band_priority.get(cat, 5)
                    # Slightly deprioritize topics already completed in tutoring when other gaps exist
                    rank = base_rank * 10 + (4 if topic.topic_id in completed_tids else 0)
                    if cat == MASTERY_NEEDS_FOUNDATION:
                        tag = "Priority Foundation"
                        reason = "Your diagnostic results show building fundamentals here will have the biggest impact."
                    elif cat == MASTERY_NEEDS_PRACTICE:
                        tag = "Focus Topic"
                        reason = "Guided examples and practice will quickly strengthen your accuracy on this topic."
                    elif cat == MASTERY_DEVELOPING:
                        tag = "Almost Mastered"
                        reason = "You're close to strong understanding — one focused session will lock this in."
                    else:
                        tag = "Next in Curriculum"
                        reason = f"Recommended next concept in {unit.name} following your approved curriculum order."

                rec = LessonRecommendation(
                    subject=subj,
                    unit_id=unit.unit_id,
                    unit_name=unit.name,
                    topic_id=topic.topic_id,
                    topic_name=topic.name,
                    reason=reason,
                    priority_tag=tag,
                )
                cand_key = (rank, topic.suggested_learning_order)
                if best_candidate is None or cand_key < (best_candidate[0], best_candidate[1]):
                    best_candidate = (cand_key[0], cand_key[1], rec)

        return best_candidate[2] if best_candidate else None
