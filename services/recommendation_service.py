"""Prioritized learning recommendation generator honoring prerequisites and demonstrated mastery."""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Set

from config import (
    MASTERY_DEVELOPING,
    MASTERY_NEEDS_FOUNDATION,
    MASTERY_NEEDS_PRACTICE,
    MASTERY_NOT_ENOUGH_EVIDENCE,
    MASTERY_STRONG,
)
from models.assessment_models import (
    MistakeItem,
    RecommendationItem,
    TopicMasteryRecord,
)
from models.curriculum_models import CurriculumAnalysisModel


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


class RecommendationService:
    """Builds encouraging, prerequisite-first learning recommendations after assessments."""

    def generate_recommendations(
        self,
        curriculum: Optional[CurriculumAnalysisModel],
        mastery_records: List[TopicMasteryRecord],
        mistakes: List[MistakeItem],
        pattern_summary: Optional[List[str]] = None,
    ) -> List[RecommendationItem]:
        """Prioritize missing prerequisites first, then lowest mastery topics, skipping strong ones."""
        recs: List[RecommendationItem] = []

        # Map topic_id and normalized topic name -> mastery record
        by_id: Dict[str, TopicMasteryRecord] = {m.topic_id: m for m in mastery_records}
        by_name: Dict[str, TopicMasteryRecord] = {
            _norm(m.topic_name): m for m in mastery_records
        }

        # Identify topics needing attention (strictly exclude Strong Understanding!)
        needing_work: List[TopicMasteryRecord] = [
            m
            for m in mastery_records
            if m.mastery_category
            in (MASTERY_NEEDS_FOUNDATION, MASTERY_NEEDS_PRACTICE, MASTERY_DEVELOPING)
        ]

        # Build prerequisite lookup from approved curriculum
        prereq_names_by_topic: Dict[str, List[str]] = {}
        order_by_topic: Dict[str, int] = {}
        if curriculum is not None:
            for unit in curriculum.units:
                for topic in unit.topics:
                    prereq_names_by_topic[topic.topic_id] = [
                        p.name for p in topic.prerequisites if p.name.strip()
                    ]
                    order_by_topic[topic.topic_id] = topic.suggested_learning_order

        # 1. Surface prerequisites of struggling topics FIRST (unless already Strong Understanding)
        added_keys: Set[str] = set()
        for m in sorted(
            needing_work,
            key=lambda r: (
                0 if r.mastery_category == MASTERY_NEEDS_FOUNDATION else (1 if r.mastery_category == MASTERY_NEEDS_PRACTICE else 2),
                order_by_topic.get(r.topic_id, 999),
            ),
        ):
            for prereq_name in prereq_names_by_topic.get(m.topic_id, []):
                p_norm = _norm(prereq_name)
                if p_norm in added_keys:
                    continue
                p_rec = by_name.get(p_norm)
                if p_rec is not None and p_rec.mastery_category == MASTERY_STRONG:
                    continue
                added_keys.add(p_norm)
                recs.append(
                    RecommendationItem(
                        priority=len(recs) + 1,
                        title=f"Review foundational prerequisite: {prereq_name}",
                        reason=f"Strengthening this foundation will make '{m.topic_name}' much easier.",
                        topic_id=p_rec.topic_id if p_rec else "",
                        topic_name=prereq_name,
                        is_prerequisite=True,
                    )
                )

        # 2. Add targeted mistake pattern actions (e.g., inequality sign rules, graphing practice)
        mistake_cats = {m.mistake_category for m in mistakes}
        if "Sign error" in mistake_cats:
            recs.append(
                RecommendationItem(
                    priority=len(recs) + 1,
                    title="Review sign rules and inequality direction flips",
                    reason="Practicing careful sign checks and reversing inequality signs with negative numbers will boost accuracy.",
                )
            )
        if "Graph interpretation error" in mistake_cats:
            recs.append(
                RecommendationItem(
                    priority=len(recs) + 1,
                    title="Practice reading key features on coordinate graphs",
                    reason="Focus on slope, intercepts, vertices, and solid vs. dashed inequality boundaries.",
                )
            )

        # 3. Prioritize topics by mastery band (Needs Foundation -> Needs Practice -> Developing)
        band_rank = {
            MASTERY_NEEDS_FOUNDATION: 0,
            MASTERY_NEEDS_PRACTICE: 1,
            MASTERY_DEVELOPING: 2,
        }
        for m in sorted(
            needing_work,
            key=lambda r: (band_rank.get(r.mastery_category, 9), order_by_topic.get(r.topic_id, 999)),
        ):
            t_norm = _norm(m.topic_name)
            if t_norm in added_keys:
                continue
            added_keys.add(t_norm)
            if m.mastery_category == MASTERY_NEEDS_FOUNDATION:
                action = f"Build core fundamentals in {m.topic_name}"
                reason = "Start with step-by-step examples and key definitions before timed practice."
            elif m.mastery_category == MASTERY_NEEDS_PRACTICE:
                action = f"Complete guided practice on {m.topic_name}"
                reason = "You have a start here — targeted practice problems will solidify your accuracy."
            else:
                action = f"Polish mastery of {m.topic_name}"
                reason = "You are close to strong understanding; a few mixed-difficulty problems will lock it in."

            recs.append(
                RecommendationItem(
                    priority=len(recs) + 1,
                    title=action,
                    reason=reason,
                    topic_id=m.topic_id,
                    topic_name=m.topic_name,
                    is_prerequisite=False,
                )
            )

        # 4. Suggest collecting more evidence for topics with < min_questions
        not_enough = [
            m for m in mastery_records if m.mastery_category == MASTERY_NOT_ENOUGH_EVIDENCE
        ]
        if not_enough:
            sample_names = ", ".join(m.topic_name for m in not_enough[:3])
            recs.append(
                RecommendationItem(
                    priority=len(recs) + 1,
                    title=f"Complete a few more practice questions on: {sample_names}",
                    reason="More independent questions are needed to give you a reliable mastery estimate on these topics.",
                )
            )

        # 5. Closing step: reassess or advance
        if needing_work:
            recs.append(
                RecommendationItem(
                    priority=len(recs) + 1,
                    title="Reassess these topics after focused practice",
                    reason="Take a fresh diagnostic check once you've practiced to measure your growth.",
                )
            )
        elif any(m.mastery_category == MASTERY_STRONG for m in mastery_records):
            recs.append(
                RecommendationItem(
                    priority=len(recs) + 1,
                    title="Great work! Continue to the next unit or try Advanced challenge questions",
                    reason="You demonstrated strong understanding on the assessed topics — no unnecessary revision needed.",
                )
            )

        # Keep concise, well-ordered top 6 recommendations
        final = recs[:6]
        for idx, item in enumerate(final, start=1):
            item.priority = idx
        return final
