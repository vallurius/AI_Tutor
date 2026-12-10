"""Transparent preliminary topic mastery scoring service (independent performance only)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from config import (
    MASTERY_DEVELOPING,
    MASTERY_MIN_QUESTIONS,
    MASTERY_NEEDS_FOUNDATION,
    MASTERY_NEEDS_PRACTICE,
    MASTERY_NOT_ASSESSED,
    MASTERY_NOT_ENOUGH_EVIDENCE,
    MASTERY_STRONG,
)
from models.assessment_models import QuestionModel, TopicMasteryRecord
from models.curriculum_models import CurriculumAnalysisModel

_DIFFICULTY_WEIGHTS: Dict[str, float] = {
    "Beginner": 1.0,
    "Intermediate": 1.2,
    "Advanced": 1.4,
}


def classify_mastery_percentage(pct: float) -> str:
    """Map an independent mastery percentage to the initial Phase 3 mastery band."""
    if pct >= 80.0:
        return MASTERY_STRONG
    if pct >= 60.0:
        return MASTERY_DEVELOPING
    if pct >= 40.0:
        return MASTERY_NEEDS_PRACTICE
    return MASTERY_NEEDS_FOUNDATION


class MasteryService:
    """Calculates transparent, preliminary topic-level mastery estimates from diagnostic results."""

    def __init__(self, min_questions_for_classification: int = MASTERY_MIN_QUESTIONS) -> None:
        self.min_questions = max(1, int(min_questions_for_classification))

    def compute_topic_mastery(
        self,
        student_id: int,
        subject: str,
        curriculum: Optional[CurriculumAnalysisModel],
        questions_by_id: Dict[str, QuestionModel],
        answers: List[Dict[str, Any]],
    ) -> List[TopicMasteryRecord]:
        """Compute per-topic mastery strictly from independent (unhinted, first-attempt) answers."""
        topic_meta: Dict[str, Dict[str, str]] = {}
        if curriculum is not None:
            for unit in curriculum.units:
                for topic in unit.topics:
                    if not topic.outside_exam_syllabus:
                        topic_meta[topic.topic_id] = {
                            "unit_id": unit.unit_id,
                            "unit_name": unit.name,
                            "topic_name": topic.name,
                        }

        # Include any topics present in questions even if curriculum changed slightly
        for qm in questions_by_id.values():
            if qm.topic_id and qm.topic_id not in topic_meta:
                topic_meta[qm.topic_id] = {
                    "unit_id": qm.unit_id,
                    "unit_name": qm.unit_name,
                    "topic_name": qm.topic_name or qm.topic_id,
                }

        answers_by_topic: Dict[str, List[Dict[str, Any]]] = {}
        for ans in answers:
            tid = ans.get("topic_id") or (
                questions_by_id[ans["question_id"]].topic_id
                if ans["question_id"] in questions_by_id
                else ""
            )
            if tid:
                answers_by_topic.setdefault(tid, []).append(ans)

        records: List[TopicMasteryRecord] = []
        for topic_id, meta in topic_meta.items():
            t_answers = answers_by_topic.get(topic_id, [])
            non_skipped = [a for a in t_answers if not a.get("is_skipped")]

            if not t_answers:
                records.append(
                    TopicMasteryRecord(
                        student_id=student_id,
                        subject=subject,
                        unit_id=meta["unit_id"],
                        unit_name=meta["unit_name"],
                        topic_id=topic_id,
                        topic_name=meta["topic_name"],
                        mastery_percentage=None,
                        mastery_category=MASTERY_NOT_ASSESSED,
                    )
                )
                continue

            indep_attempted = 0
            indep_correct = 0
            hinted_correct = 0
            retry_correct = 0
            weighted_earned = 0.0
            weighted_possible = 0.0

            for a in non_skipped:
                diff = a.get("difficulty_level", "Intermediate")
                weight = _DIFFICULTY_WEIGHTS.get(diff, 1.0)
                is_retry = int(a.get("attempt_count", 1)) > 1
                used_hint = bool(a.get("hint_used", False))
                is_indep_ok = bool(a.get("independent_correct", False))

                # Count independent performance strictly (no hints, first attempt)
                if not used_hint and not is_retry:
                    indep_attempted += 1
                    weighted_possible += weight
                    if is_indep_ok:
                        indep_correct += 1
                        weighted_earned += weight * float(a.get("partial_credit", 1.0) or 1.0)
                    elif float(a.get("partial_credit", 0.0)) > 0.0:
                        weighted_earned += weight * float(a["partial_credit"])
                else:
                    # Hinted or retry answers are recorded separately and NOT treated as independent mastery
                    if a.get("is_correct"):
                        if used_hint:
                            hinted_correct += 1
                        if is_retry:
                            retry_correct += 1
                    # Still count the initial failed attempt as an independent attempt if it was a retry
                    if is_retry and not used_hint:
                        indep_attempted += 1
                        weighted_possible += weight

            if indep_attempted < self.min_questions:
                pct: Optional[float] = None
                category = MASTERY_NOT_ENOUGH_EVIDENCE
                weighted_score = 0.0
            else:
                pct = round((weighted_earned / weighted_possible) * 100.0, 1) if weighted_possible > 0 else 0.0
                pct = max(0.0, min(100.0, pct))
                category = classify_mastery_percentage(pct)
                weighted_score = pct

            records.append(
                TopicMasteryRecord(
                    student_id=student_id,
                    subject=subject,
                    unit_id=meta["unit_id"],
                    unit_name=meta["unit_name"],
                    topic_id=topic_id,
                    topic_name=meta["topic_name"],
                    mastery_percentage=pct,
                    mastery_category=category,
                    independent_correct=indep_correct,
                    independent_attempted=indep_attempted,
                    hinted_correct=hinted_correct,
                    retry_correct=retry_correct,
                    total_attempted=len(non_skipped),
                    weighted_score=weighted_score,
                    is_preliminary=True,
                )
            )

        return records

    @staticmethod
    def compute_unit_performance(
        questions_by_id: Dict[str, QuestionModel],
        answers: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Aggregate unit-wise accuracy for the Results Dashboard unit performance chart."""
        unit_buckets: Dict[str, Dict[str, Any]] = {}
        for ans in answers:
            qm = questions_by_id.get(ans["question_id"])
            u_name = (qm.unit_name if qm else "") or "General"
            bucket = unit_buckets.setdefault(
                u_name, {"unit_name": u_name, "correct": 0, "total": 0, "skipped": 0}
            )
            bucket["total"] += 1
            if ans.get("is_skipped"):
                bucket["skipped"] += 1
            elif ans.get("independent_correct") or ans.get("is_correct"):
                bucket["correct"] += 1

        results: List[Dict[str, Any]] = []
        for bucket in unit_buckets.values():
            answered = max(1, bucket["total"] - bucket["skipped"])
            pct = round((bucket["correct"] / float(answered)) * 100.0, 1) if bucket["total"] > bucket["skipped"] else 0.0
            results.append(
                {
                    "unit_name": bucket["unit_name"],
                    "correct": bucket["correct"],
                    "total": bucket["total"],
                    "skipped": bucket["skipped"],
                    "accuracy_pct": pct,
                }
            )
        return results
