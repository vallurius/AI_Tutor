"""Reusable hybrid Answer Evaluator (deterministic SymPy/exact first, Groq rubric only when needed)."""

from __future__ import annotations

import re
from typing import Any, Dict, Optional

from models.assessment_models import (
    AnswerEvaluationResult,
    QuestionModel,
    ShortAnswerLLMReview,
)
from prompts.assessment_prompts import (
    SHORT_ANSWER_EVAL_SYSTEM_PROMPT,
    build_short_answer_rubric_prompt,
)
from services.llm_service import GroqLLMService, LLMServiceError
from services.math_evaluator import MathEvaluator


def _normalize_text(text: str) -> str:
    cleaned = re.sub(r"[^\w\s./+-]", "", (text or "").strip().lower())
    return re.sub(r"\s+", " ", cleaned).strip()


class AnswerEvaluator:
    """Evaluates student answers deterministically wherever possible, using Groq only for subjective short answers."""

    def __init__(
        self,
        math_evaluator: Optional[MathEvaluator] = None,
        llm_service: Optional[GroqLLMService] = None,
    ) -> None:
        self.math = math_evaluator or MathEvaluator()
        self.llm = llm_service

    def evaluate(
        self,
        question: QuestionModel,
        student_answer: str,
        grade_level: str = "Grade 8",
        allow_llm_rubric: bool = True,
    ) -> AnswerEvaluationResult:
        """Evaluate a submitted answer and return structured correctness, credit, method, and confidence."""
        raw_ans = (student_answer or "").strip()
        if not raw_ans:
            return AnswerEvaluationResult(
                is_correct=False,
                partial_credit=0.0,
                evaluation_method="deterministic_empty",
                evaluation_confidence=1.0,
                feedback="No answer was entered.",
            )

        qtype = question.question_type

        if qtype == "true_false":
            return self._eval_true_false(question, raw_ans)

        if qtype == "multiple_choice" or (qtype == "graph_based" and question.answer_options):
            return self._eval_multiple_choice(question, raw_ans)

        if qtype in ("numerical", "mathematical_expression", "graph_based"):
            return self._eval_mathematical(question, raw_ans)

        if qtype == "fill_in_the_blank":
            return self._eval_fill_in_blank(question, raw_ans)

        return self._eval_short_answer(
            question=question,
            student_answer=raw_ans,
            grade_level=grade_level,
            allow_llm_rubric=allow_llm_rubric,
        )

    @staticmethod
    def _eval_true_false(
        question: QuestionModel, student_answer: str
    ) -> AnswerEvaluationResult:
        s_norm = student_answer.strip().lower()
        e_norm = question.correct_answer.strip().lower()
        s_bool = "true" if s_norm in ("true", "t", "yes") else ("false" if s_norm in ("false", "f", "no") else s_norm)
        is_ok = s_bool == e_norm
        return AnswerEvaluationResult(
            is_correct=is_ok,
            partial_credit=1.0 if is_ok else 0.0,
            evaluation_method="deterministic_true_false",
            evaluation_confidence=1.0,
            feedback=(
                "Correct!" if is_ok else f"Not quite. {question.explanation}".strip()
            ),
        )

    def _eval_multiple_choice(
        self, question: QuestionModel, student_answer: str
    ) -> AnswerEvaluationResult:
        s_norm = _normalize_text(student_answer)
        e_norm = _normalize_text(question.correct_answer)
        is_ok = s_norm == e_norm

        if not is_ok:
            # Check accepted alternatives or math equivalence as safety net
            for alt in question.accepted_alternative_answers:
                if _normalize_text(alt) == s_norm:
                    is_ok = True
                    break
        if not is_ok:
            math_res = self.math.check_equivalence(
                student_answer,
                question.correct_answer,
                question.accepted_alternative_answers,
            )
            if math_res.parse_succeeded and math_res.is_equivalent:
                is_ok = True

        return AnswerEvaluationResult(
            is_correct=is_ok,
            partial_credit=1.0 if is_ok else 0.0,
            evaluation_method="deterministic_mcq",
            evaluation_confidence=1.0,
            feedback=(
                "Great job — that's correct!"
                if is_ok
                else f"Not quite yet. {question.explanation}".strip()
            ),
            detected_error_hint=(
                "graph_interpretation_error"
                if (not is_ok and question.question_type == "graph_based")
                else ""
            ),
        )

    def _eval_mathematical(
        self, question: QuestionModel, student_answer: str
    ) -> AnswerEvaluationResult:
        res = self.math.check_equivalence(
            student_answer=student_answer,
            expected_answer=question.correct_answer,
            accepted_alternatives=question.accepted_alternative_answers,
        )
        if res.is_equivalent:
            return AnswerEvaluationResult(
                is_correct=True,
                partial_credit=1.0,
                evaluation_method=f"deterministic_{res.method}",
                evaluation_confidence=1.0,
                feedback="Correct! Your mathematical answer is equivalent to the solution.",
            )

        # Fallback exact text match ONLY when SymPy could not parse (e.g., non-algebraic interval text)
        if not res.parse_succeeded:
            all_targets = [question.correct_answer] + list(question.accepted_alternative_answers)
            s_compact = re.sub(r"\s+", " ", student_answer.strip().lower())
            if any(s_compact == re.sub(r"\s+", " ", t.strip().lower()) for t in all_targets):
                return AnswerEvaluationResult(
                    is_correct=True,
                    partial_credit=1.0,
                    evaluation_method="deterministic_exact",
                    evaluation_confidence=1.0,
                    feedback="Correct!",
                )

        hint_msg = ""
        if res.detected_error_hint == "inequality_sign_not_reversed":
            hint_msg = "Check the direction of your inequality sign — remember to reverse it when multiplying or dividing by a negative number."
        elif res.detected_error_hint == "sign_error":
            hint_msg = "Your value has the opposite sign — double-check positive and negative signs."
        elif res.detected_error_hint == "unit_mismatch":
            hint_msg = res.detail or "Double-check the units in your answer."

        feedback = " ".join(
            part for part in [hint_msg, question.explanation] if part
        ).strip() or "Not quite right — review the step-by-step solution."

        return AnswerEvaluationResult(
            is_correct=False,
            partial_credit=0.0,
            evaluation_method=f"deterministic_{res.method}",
            evaluation_confidence=1.0 if res.parse_succeeded else 0.85,
            feedback=feedback,
            detected_error_hint=res.detected_error_hint
            or ("graph_interpretation_error" if question.question_type == "graph_based" else ""),
        )

    def _eval_fill_in_blank(
        self, question: QuestionModel, student_answer: str
    ) -> AnswerEvaluationResult:
        s_norm = _normalize_text(student_answer)
        targets = [question.correct_answer] + list(question.accepted_alternative_answers)
        if any(s_norm == _normalize_text(t) for t in targets):
            return AnswerEvaluationResult(
                is_correct=True,
                partial_credit=1.0,
                evaluation_method="deterministic_fill_blank",
                evaluation_confidence=1.0,
                feedback="Correct!",
            )

        # Also check SymPy math equivalence for numerical/formula blanks
        math_res = self.math.check_equivalence(
            student_answer,
            question.correct_answer,
            question.accepted_alternative_answers,
        )
        if math_res.parse_succeeded and math_res.is_equivalent:
            return AnswerEvaluationResult(
                is_correct=True,
                partial_credit=1.0,
                evaluation_method=f"deterministic_{math_res.method}",
                evaluation_confidence=1.0,
                feedback="Correct!",
            )

        return AnswerEvaluationResult(
            is_correct=False,
            partial_credit=0.0,
            evaluation_method="deterministic_fill_blank",
            evaluation_confidence=1.0,
            feedback=question.explanation or "Not quite right — check the expected term.",
            detected_error_hint=math_res.detected_error_hint,
        )

    def _eval_short_answer(
        self,
        question: QuestionModel,
        student_answer: str,
        grade_level: str,
        allow_llm_rubric: bool,
    ) -> AnswerEvaluationResult:
        # 1. Fast deterministic check first (no LLM call needed on exact or math-equivalent match!)
        s_norm = _normalize_text(student_answer)
        targets = [question.correct_answer] + list(question.accepted_alternative_answers)
        if any(s_norm == _normalize_text(t) for t in targets):
            return AnswerEvaluationResult(
                is_correct=True,
                partial_credit=1.0,
                evaluation_method="deterministic_short_exact",
                evaluation_confidence=1.0,
                feedback="Correct!",
            )

        math_res = self.math.check_equivalence(
            student_answer,
            question.correct_answer,
            question.accepted_alternative_answers,
        )
        if math_res.parse_succeeded and math_res.is_equivalent:
            return AnswerEvaluationResult(
                is_correct=True,
                partial_credit=1.0,
                evaluation_method=f"deterministic_{math_res.method}",
                evaluation_confidence=1.0,
                feedback="Correct!",
            )

        # 2. Rubric-based Groq evaluation when available and consented
        if allow_llm_rubric and self.llm is not None and self.llm.is_configured():
            prompt = build_short_answer_rubric_prompt(
                grade_level=grade_level,
                subject=question.subject,
                topic_name=question.topic_name,
                question_text=question.question_text,
                correct_answer=question.correct_answer,
                explanation=question.explanation,
                student_answer=student_answer,
            )
            try:
                res = self.llm.generate_structured_json(
                    system_prompt=SHORT_ANSWER_EVAL_SYSTEM_PROMPT,
                    user_prompt=prompt,
                    response_model=ShortAnswerLLMReview,
                    operation="short_answer_rubric",
                    use_cache=True,
                )
                review: ShortAnswerLLMReview = res.data
                uncertain = review.needs_review or review.confidence < 0.7
                return AnswerEvaluationResult(
                    is_correct=bool(review.is_correct),
                    partial_credit=float(review.partial_credit),
                    evaluation_method="llm_rubric",
                    evaluation_confidence=float(review.confidence),
                    feedback=review.feedback or question.explanation,
                    needs_review=uncertain,
                    detected_error_hint=(
                        "" if review.is_correct else review.mistake_category
                    ),
                )
            except LLMServiceError:
                pass

        # 3. Transparent local keyword-overlap fallback marked needs_review=True
        stop = {"the", "a", "an", "is", "are", "of", "to", "in", "and", "or", "that", "it", "for", "with"}
        expected_tokens = {
            w for w in _normalize_text(question.correct_answer).split() if len(w) > 2 and w not in stop
        }
        student_tokens = {
            w for w in s_norm.split() if len(w) > 2 and w not in stop
        }
        overlap = (
            len(expected_tokens & student_tokens) / float(len(expected_tokens))
            if expected_tokens
            else 0.0
        )
        is_ok = overlap >= 0.75
        partial = round(overlap, 2) if overlap >= 0.4 else 0.0
        return AnswerEvaluationResult(
            is_correct=is_ok,
            partial_credit=1.0 if is_ok else partial,
            evaluation_method="local_keyword_review_recommended",
            evaluation_confidence=round(min(0.65, max(0.35, overlap)), 2),
            feedback=(
                "Your answer matches key concepts (marked for review)."
                if is_ok
                else f"Compare your response with the solution: {question.explanation}"
            ),
            needs_review=True,
        )
