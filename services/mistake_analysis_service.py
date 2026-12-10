"""Batched mistake classification and knowledge-gap analysis with strict evidence guardrails."""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

from config import MISTAKE_CATEGORIES
from models.assessment_models import (
    MistakeAnalysisLLMResponse,
    MistakeItem,
    QuestionModel,
)
from prompts.assessment_prompts import (
    MISTAKE_ANALYSIS_SYSTEM_PROMPT,
    build_mistake_analysis_prompt,
)
from services.llm_service import GroqLLMService, LLMServiceError

_HINT_TO_CATEGORY: Dict[str, str] = {
    "sign_error": "Sign error",
    "inequality_sign_not_reversed": "Sign error",
    "strict_vs_inclusive_inequality": "Incorrect interpretation",
    "unit_mismatch": "Incorrect interpretation",
    "swapped_coordinates": "Graph interpretation error",
    "graph_interpretation_error": "Graph interpretation error",
}


class MistakeAnalysisService:
    """Classifies incorrect answers in batches while separating confirmed patterns from AI inferences."""

    def __init__(self, llm_service: Optional[GroqLLMService] = None) -> None:
        self.llm = llm_service

    def analyze_incorrect_answers(
        self,
        student: Dict[str, Any],
        subject: str,
        questions_by_id: Dict[str, QuestionModel],
        answers: List[Dict[str, Any]],
        use_llm: bool = True,
    ) -> Tuple[List[MistakeItem], List[str]]:
        """Analyze incorrect answers and return per-question classifications + pattern summary."""
        incorrect = [
            a for a in answers if not a.get("is_correct") and not a.get("is_skipped")
        ]
        if not incorrect:
            return [], []

        topic_error_counts = Counter(a.get("topic_id", "") for a in incorrect)
        hint_counts = Counter(
            a.get("detected_error_hint", "")
            for a in incorrect
            if a.get("detected_error_hint")
        )

        # Build deterministic baseline first (fast, factual, never hallucinates)
        baseline_by_qid: Dict[str, MistakeItem] = {}
        pattern_notes: List[str] = []

        if hint_counts.get("inequality_sign_not_reversed", 0) >= 2:
            pattern_notes.append(
                "Confirmed pattern: Inequality sign was not reversed across multiple problems when working with negative factors."
            )
        elif hint_counts.get("sign_error", 0) >= 2:
            pattern_notes.append(
                "Confirmed pattern: Sign errors appeared in multiple numerical/algebraic responses."
            )
        if hint_counts.get("graph_interpretation_error", 0) >= 2:
            pattern_notes.append(
                "Confirmed pattern: Multiple graph-based questions were missed; reviewing coordinate plane reading will help."
            )

        for ans in incorrect:
            qid = ans["question_id"]
            qm = questions_by_id.get(qid)
            topic_id = ans.get("topic_id") or (qm.topic_id if qm else "")
            topic_name = qm.topic_name if qm else topic_id
            qtype = qm.question_type if qm else "multiple_choice"
            hint = ans.get("detected_error_hint", "")
            repeated_topic = topic_error_counts[topic_id] >= 2

            if hint in _HINT_TO_CATEGORY:
                cat = _HINT_TO_CATEGORY[hint]
                basis = "confirmed_pattern" if hint_counts[hint] >= 2 else "ai_inferred"
                if hint == "inequality_sign_not_reversed":
                    expl = (
                        "Observed inequality direction was reversed relative to the expected solution. "
                        "Remember to flip the inequality sign whenever multiplying or dividing both sides by a negative number."
                    )
                elif hint == "sign_error":
                    expl = "Observed opposite positive/negative sign compared to the expected value."
                elif hint == "unit_mismatch":
                    expl = "Observed unit difference compared to the expected unit."
                else:
                    expl = (
                        qm.common_misconception
                        if (qm and qm.common_misconception)
                        else "Review how key features (slope, intercepts, vertex, or shading) appear on the graph."
                    )
            elif qtype == "multiple_choice" and not repeated_topic:
                # Guardrail: never assume exact student reasoning from ONE multiple-choice miss
                cat = "Insufficient evidence to classify"
                basis = "single_response_limited"
                expl = (
                    "Only one multiple-choice question was missed for this topic, so there isn't enough evidence "
                    "to pinpoint the exact reason. Review the step-by-step solution to check your approach."
                )
            elif repeated_topic:
                cat = "Conceptual misunderstanding"
                basis = "confirmed_pattern"
                expl = (
                    f"Multiple questions on {topic_name} were missed. "
                    + (
                        f"A common challenge here is: {qm.common_misconception}"
                        if (qm and qm.common_misconception)
                        else "Reviewing the core definitions and worked examples will build confidence."
                    )
                )
            else:
                cat = "Calculation error" if qtype in ("numerical", "mathematical_expression") else "Insufficient evidence to classify"
                basis = "single_response_limited"
                expl = (
                    qm.explanation
                    if (qm and qm.explanation)
                    else "Review the step-by-step solution and retry a similar question."
                )

            baseline_by_qid[qid] = MistakeItem(
                question_id=qid,
                topic_id=topic_id,
                topic_name=topic_name,
                mistake_category=cat,
                evidence_basis=basis,  # type: ignore[arg-type]
                explanation=expl,
                relevant_concept=(
                    qm.learning_objective or qm.topic_name if qm else topic_name
                ),
                recommended_action=f"Review '{topic_name}' and complete 2–3 guided practice problems.",
            )

        # Optionally enrich in ONE batched Groq call if consented & configured
        if (
            use_llm
            and student.get("ai_consent_granted")
            and self.llm is not None
            and self.llm.is_configured()
        ):
            batch_payload = []
            for ans in incorrect:
                qid = ans["question_id"]
                qm = questions_by_id.get(qid)
                if qm is None:
                    continue
                batch_payload.append(
                    {
                        "question_id": qid,
                        "topic_id": qm.topic_id,
                        "topic_name": qm.topic_name,
                        "question_type": qm.question_type,
                        "question_text": qm.question_text,
                        "student_answer": ans.get("student_answer", ""),
                        "correct_answer": qm.correct_answer,
                        "common_misconception": qm.common_misconception,
                        "deterministic_error_hint": ans.get("detected_error_hint", ""),
                        "topic_miss_count_in_assessment": topic_error_counts[qm.topic_id],
                    }
                )

            if batch_payload:
                prompt = build_mistake_analysis_prompt(
                    subject=subject,
                    grade_level=str(student.get("grade_level", "Grade 8")),
                    learning_preferences=list(student.get("learning_preferences") or []),
                    incorrect_items=batch_payload,
                )
                try:
                    res = self.llm.generate_structured_json(
                        system_prompt=MISTAKE_ANALYSIS_SYSTEM_PROMPT,
                        user_prompt=prompt,
                        response_model=MistakeAnalysisLLMResponse,
                        operation="mistake_analysis_batch",
                        use_cache=True,
                    )
                    llm_out: MistakeAnalysisLLMResponse = res.data
                    for note in llm_out.pattern_summary:
                        if note.strip() and note.strip() not in pattern_notes:
                            pattern_notes.append(note.strip())

                    for item in llm_out.mistakes:
                        if item.question_id not in baseline_by_qid:
                            continue
                        base = baseline_by_qid[item.question_id]
                        # Enforce guardrail: single MCQ without deterministic hint cannot claim confirmed_pattern
                        qm = questions_by_id.get(item.question_id)
                        if (
                            qm
                            and qm.question_type == "multiple_choice"
                            and topic_error_counts[qm.topic_id] < 2
                            and not any(
                                a.get("detected_error_hint")
                                for a in incorrect
                                if a["question_id"] == item.question_id
                            )
                        ):
                            item.evidence_basis = "single_response_limited"

                        if item.mistake_category not in MISTAKE_CATEGORIES:
                            item.mistake_category = base.mistake_category

                        item.topic_id = base.topic_id
                        item.topic_name = base.topic_name
                        if not item.relevant_concept:
                            item.relevant_concept = base.relevant_concept
                        if not item.recommended_action:
                            item.recommended_action = base.recommended_action
                        baseline_by_qid[item.question_id] = item
                except LLMServiceError:
                    # Keep deterministic baseline gracefully without failing assessment completion
                    pass

        ordered = [baseline_by_qid[a["question_id"]] for a in incorrect if a["question_id"] in baseline_by_qid]
        return ordered, pattern_notes
