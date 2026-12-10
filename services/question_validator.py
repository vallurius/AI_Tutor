"""Deterministic question quality, grounding, math consistency, and graph validation service."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from models.assessment_models import (
    QuestionModel,
    compute_question_text_hash,
)
from models.curriculum_models import SourceReference
from services.graph_service import GraphService
from services.math_evaluator import MathEvaluator

_PLACEHOLDER_RE = re.compile(r"(\[insert|todo|tbd|lorem ipsum|<blank_here>)", flags=re.IGNORECASE)
_GRAPH_REF_RE = re.compile(
    r"\b(the graph|graph shown|graph below|shown in the graph|number line below|diagram below|plotted above|plotted below)\b",
    flags=re.IGNORECASE,
)


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


class QuestionValidator:
    """Validates AI-generated questions before caching or displaying them to students."""

    def __init__(
        self,
        math_evaluator: Optional[MathEvaluator] = None,
        graph_service: Optional[GraphService] = None,
    ) -> None:
        self.math = math_evaluator or MathEvaluator()
        self.graph_service = graph_service or GraphService(self.math)

    def validate_question(
        self,
        question: QuestionModel,
        allowed_topic_ids: Set[str],
        allowed_docs: Sequence[Dict[str, Any]],
        seen_hashes: Optional[Set[str]] = None,
    ) -> Tuple[bool, List[str]]:
        """Validate clarity, topic match, options uniqueness, math parseability, graphs, and citations."""
        errors: List[str] = []

        # 1. Text clarity & ambiguity checks
        q_text = (question.question_text or "").strip()
        if len(q_text) < 12:
            errors.append("Question text is too short or incomplete.")
        if _PLACEHOLDER_RE.search(q_text):
            errors.append("Question contains unresolved placeholder text.")

        # 2. Duplicate prevention
        q_hash = compute_question_text_hash(q_text)
        if seen_hashes is not None and q_hash in seen_hashes:
            errors.append("Duplicate question text detected.")

        # 3. Topic match against selected curriculum
        if allowed_topic_ids and question.topic_id not in allowed_topic_ids:
            errors.append(
                f"Question topic_id '{question.topic_id}' does not match selected curriculum topics."
            )

        # 4. Question-type specific validation
        qtype = question.question_type
        if qtype == "multiple_choice":
            self._validate_mcq(question, errors)
        elif qtype == "true_false":
            self._validate_true_false(question, errors)
        elif qtype in ("numerical", "mathematical_expression"):
            self._validate_math_answer(question, errors)
        elif qtype == "graph_based":
            self._validate_graph_question(question, errors)
            if question.answer_options:
                self._validate_mcq(question, errors)
        else:
            # fill_in_the_blank or short_answer
            if not question.correct_answer.strip():
                errors.append("Correct answer is empty.")

        # 5. If question text references a graph/number line, ensure graph_spec is actually present!
        if qtype != "graph_based" and _GRAPH_REF_RE.search(q_text):
            if question.graph_spec is None:
                errors.append(
                    "Question references a graph or diagram, but no graph specification was provided."
                )
            else:
                ok_g, g_notes = self.graph_service.validate_graph_spec(
                    question.graph_spec, question.correct_answer
                )
                if not ok_g:
                    errors.extend(g_notes)

        # 6. Explanation consistency
        if not (question.explanation or "").strip() and not question.step_by_step_solution:
            errors.append("Question must include an explanation or step-by-step solution.")

        # 7. Ground source references strictly against student's uploaded documents
        self._ground_sources(question, allowed_docs, errors)

        is_valid = len(errors) == 0
        question.validation_status = "valid" if is_valid else "rejected"
        question.validation_notes = list(errors)
        return is_valid, errors

    def _validate_mcq(self, question: QuestionModel, errors: List[str]) -> None:
        opts = [o.strip() for o in question.answer_options if o.strip()]
        if len(opts) < 3 or len(opts) > 6:
            errors.append("Multiple-choice question must contain between 3 and 6 answer options.")
            return

        # Deduplicate check (case-insensitive)
        norm_opts = [_norm(o) for o in opts]
        if len(set(norm_opts)) != len(norm_opts):
            errors.append("Multiple-choice options contain duplicates.")
            return

        # Ensure exactly ONE option matches correct_answer
        ans_norm = _norm(question.correct_answer)
        exact_matches = [idx for idx, o in enumerate(norm_opts) if o == ans_norm]

        if len(exact_matches) == 0:
            # Check mathematical equivalence if exact string didn't match
            math_matches = [
                idx
                for idx, o in enumerate(opts)
                if self.math.check_equivalence(o, question.correct_answer).is_equivalent
            ]
            if len(math_matches) == 1:
                # Normalize correct_answer to the exact option string
                question.correct_answer = opts[math_matches[0]]
                exact_matches = math_matches
            else:
                errors.append("Multiple-choice correct_answer does not match any option.")
                return
        elif len(exact_matches) > 1:
            errors.append("Multiple-choice question has more than one identical correct option.")
            return

        # Check no two distinct options are mathematically equivalent (would make question ambiguous!)
        correct_idx = exact_matches[0]
        for idx, opt in enumerate(opts):
            if idx == correct_idx:
                continue
            eq = self.math.check_equivalence(opt, opts[correct_idx])
            if eq.parse_succeeded and eq.is_equivalent:
                errors.append(
                    f"Ambiguous multiple-choice options: '{opt}' is mathematically equivalent to '{opts[correct_idx]}'."
                )
                return

        question.answer_options = opts

    @staticmethod
    def _validate_true_false(question: QuestionModel, errors: List[str]) -> None:
        ans = question.correct_answer.strip().lower()
        if ans not in ("true", "false"):
            errors.append("True/False correct_answer must be 'True' or 'False'.")
            return
        question.answer_options = ["True", "False"]
        question.correct_answer = "True" if ans == "true" else "False"

    def _validate_math_answer(self, question: QuestionModel, errors: List[str]) -> None:
        # Must parse via MathEvaluator (handles numbers, fractions, inequalities, equations, units, points)
        check = self.math.check_equivalence(question.correct_answer, question.correct_answer)
        if not check.parse_succeeded:
            errors.append(
                f"Expected mathematical answer '{question.correct_answer}' could not be deterministically validated."
            )

    def _validate_graph_question(self, question: QuestionModel, errors: List[str]) -> None:
        if question.graph_spec is None:
            errors.append("Graph-based question is missing a programmatic graph_spec.")
            return
        ok, notes = self.graph_service.validate_graph_spec(
            question.graph_spec, question.correct_answer
        )
        if not ok:
            errors.extend(notes)

    @staticmethod
    def _ground_sources(
        question: QuestionModel,
        allowed_docs: Sequence[Dict[str, Any]],
        errors: List[str],
    ) -> None:
        if not allowed_docs:
            question.source_references = []
            return

        by_id = {int(d["id"]): d for d in allowed_docs}
        by_name = {_norm(d["original_filename"]): d for d in allowed_docs}

        grounded: List[SourceReference] = []
        seen = set()
        for ref in question.source_references:
            matched: Optional[Dict[str, Any]] = None
            if ref.document_id is not None and int(ref.document_id) in by_id:
                matched = by_id[int(ref.document_id)]
            elif _norm(ref.document_name) in by_name:
                matched = by_name[_norm(ref.document_name)]

            if matched is None:
                continue

            page_num = ref.page_number
            max_pages = matched.get("page_count")
            if page_num is not None and max_pages is not None:
                if page_num < 1 or page_num > int(max_pages):
                    page_num = None

            key = (int(matched["id"]), page_num)
            if key in seen:
                continue
            seen.add(key)

            grounded.append(
                SourceReference(
                    document_id=int(matched["id"]),
                    document_name=str(matched["original_filename"]),
                    unit_chapter=str(matched.get("unit_chapter") or ref.unit_chapter or ""),
                    page_number=page_num,
                    material_type=str(matched.get("material_type") or ""),
                    excerpt_note=ref.excerpt_note,
                )
            )

        # Keep grounded citations (never keep hallucinated external document names)
        question.source_references = grounded
