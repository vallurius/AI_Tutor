"""Controlled state-driven Tutor Orchestrator coordinating teaching stages, visuals, and practice."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from config import (
    TUTOR_SESSION_STATUS_COMPLETED,
    TUTOR_STATE_CHECKING_UNDERSTANDING,
    TUTOR_STATE_EVALUATING_ANSWER,
    TUTOR_STATE_EXPLAINING_CONCEPT,
    TUTOR_STATE_INDEPENDENT_PRACTICE,
    TUTOR_STATE_LESSON_COMPLETED,
    TUTOR_STATE_PROVIDING_HINT,
    TUTOR_STATE_RETEACHING,
    TUTOR_STATE_SESSION_PAUSED,
    TUTOR_STATE_SHOWING_EXAMPLE,
    TUTOR_STATE_TOPIC_SELECTED,
    TUTOR_STATE_WAITING_FOR_ANSWER,
)
from database.db_manager import DatabaseManager
from models.assessment_models import QuestionModel, make_question_id
from models.curriculum_models import TopicModel, UnitModel
from models.tutor_models import (
    LessonSummaryModel,
    TutorPracticeQuestionSpec,
    TutorResponseModel,
)
from services.answer_evaluator import AnswerEvaluator
from services.learning_evidence_service import LearningEvidenceService
from services.lesson_service import LessonService
from services.llm_service import LLMServiceError, LLMSpendLimitExceededError
from services.question_generator import QuestionGenerator
from services.session_memory_service import SessionMemoryService
from services.student_service import NotFoundError, ValidationError
from services.teaching_strategy_service import TeachingStrategyService
from services.tutor_service import TutorService
from services.visualization_service import VisualizationService


STAGE_ORDER: List[str] = [
    TUTOR_STATE_TOPIC_SELECTED,
    TUTOR_STATE_EXPLAINING_CONCEPT,
    TUTOR_STATE_SHOWING_EXAMPLE,
    TUTOR_STATE_CHECKING_UNDERSTANDING,
    TUTOR_STATE_INDEPENDENT_PRACTICE,
    TUTOR_STATE_LESSON_COMPLETED,
]

STAGE_LABELS: Dict[str, str] = {
    TUTOR_STATE_TOPIC_SELECTED: "1. Topic Ready",
    TUTOR_STATE_EXPLAINING_CONCEPT: "2. Concept Explained",
    TUTOR_STATE_SHOWING_EXAMPLE: "3. Worked Example & Visual",
    TUTOR_STATE_CHECKING_UNDERSTANDING: "4. Quick Check",
    TUTOR_STATE_WAITING_FOR_ANSWER: "4. Quick Check",
    TUTOR_STATE_EVALUATING_ANSWER: "4. Feedback",
    TUTOR_STATE_PROVIDING_HINT: "4. Guided Hint",
    TUTOR_STATE_RETEACHING: "3. New Approach",
    TUTOR_STATE_INDEPENDENT_PRACTICE: "5. Independent Practice",
    TUTOR_STATE_LESSON_COMPLETED: "6. Lesson Complete",
    TUTOR_STATE_SESSION_PAUSED: "Paused",
}


class TutorOrchestrator:
    """State-driven orchestrator guiding a student step-by-step through a complete interactive lesson."""

    def __init__(
        self,
        db_manager: DatabaseManager,
        lesson_service: LessonService,
        tutor_service: TutorService,
        memory_service: SessionMemoryService,
        evidence_service: LearningEvidenceService,
        strategy_service: TeachingStrategyService,
        visualization_service: VisualizationService,
        answer_evaluator: AnswerEvaluator,
        question_generator: Optional[QuestionGenerator] = None,
    ) -> None:
        self.db = db_manager
        self.lesson_service = lesson_service
        self.tutor = tutor_service
        self.memory = memory_service
        self.evidence = evidence_service
        self.strategy = strategy_service
        self.viz = visualization_service
        self.evaluator = answer_evaluator
        self.question_generator = question_generator

    def _resolve_topic(
        self, student_id: int, subject: str, topic_id: str, fallback_topic_name: str = ""
    ) -> tuple:
        curr, lookup = self.lesson_service.get_topic_lookup(student_id, subject)
        if topic_id in lookup:
            return curr, lookup[topic_id][0], lookup[topic_id][1]
        # Synthetic fallback topic if curriculum was edited after session started
        synthetic = TopicModel(
            topic_id=topic_id,
            name=fallback_topic_name or topic_id,
            description=fallback_topic_name or topic_id,
        )
        return curr, None, synthetic

    def start_or_resume_lesson(
        self,
        student: Dict[str, Any],
        subject: str,
        topic_id: str,
        force_new: bool = False,
    ) -> Dict[str, Any]:
        """Start a new guided lesson or resume an existing active/paused session for this topic."""
        student_id = int(student["id"])
        if not force_new:
            existing = self.memory.find_resumable_session(
                student_id=student_id, subject=subject, topic_id=topic_id
            )
            if existing is not None:
                if existing["session_status"] != "active":
                    existing = self.memory.resume_session(existing["id"], student_id)
                msgs = self.memory.list_messages(existing["id"], student_id)
                if msgs:
                    return {"session": existing, "messages": msgs, "resumed": True}
                # If session had no opening turn yet, generate Step 1 now
                return self._deliver_opening_explanation(student, existing)

        _, unit, topic = self._resolve_topic(student_id, subject, topic_id)
        objective = (
            topic.learning_objectives[0]
            if topic.learning_objectives
            else f"Understand and apply {topic.name}"
        )
        session = self.memory.create_session(
            student_id=student_id,
            subject=subject,
            unit_id=unit.unit_id if unit else "",
            unit_name=unit.name if unit else "",
            topic_id=topic.topic_id,
            topic_name=topic.name,
            current_objective=objective,
            break_duration_minutes=int(student.get("preferred_break_duration", 10)),
        )
        return self._deliver_opening_explanation(student, session)

    def _deliver_opening_explanation(
        self, student: Dict[str, Any], session: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Steps 1–4 of the teaching workflow: introduce topic, why it matters, prereq refresher, simple concept."""
        student_id = int(student["id"])
        _, unit, topic = self._resolve_topic(
            student_id, session["subject"], session["topic_id"], session["topic_name"]
        )
        strategy = self.strategy.select_initial_strategy(
            learning_preferences=student.get("learning_preferences") or [],
            difficulty_level=str(student.get("difficulty_level", "Intermediate")),
        )
        prior_mistakes = self.lesson_service.get_prior_mistakes_for_topic(
            student_id, session["subject"], topic.topic_id, topic.name
        )
        context = self.memory.build_compact_context(session["id"], student_id)

        directive = (
            "Begin a friendly guided lesson on this topic. "
            "1) Introduce the topic clearly. 2) Explain in 1 sentence why this concept matters. "
            "3) Briefly review key prerequisite knowledge if helpful. "
            "4) Explain ONE core idea simply using the requested teaching strategy. "
            "Do NOT dump the entire lesson or ask a practice test yet — set suggested_next_action to 'Show Me an Example'."
        )
        resp = self.tutor.generate_tutor_turn(
            student=student,
            subject=session["subject"],
            unit=unit,
            topic=topic,
            task_directive=directive,
            teaching_strategy=strategy,
            session_context=context,
            prior_mistakes=prior_mistakes,
            operation=f"tutor_intro_{topic.topic_id}",
            want_visual=(strategy == "Visual explanation"),
        )
        self.memory.append_tutor_message(
            session_id=session["id"],
            student_id=student_id,
            content=resp.explanation,
            message_type=resp.response_type,
            teaching_stage=TUTOR_STATE_EXPLAINING_CONCEPT,
            teaching_strategy=resp.teaching_strategy,
            structured_payload=resp.model_dump(mode="json"),
            concept_label=resp.title or topic.name,
        )
        updated = self.memory.update_state(
            session["id"],
            student_id,
            teaching_stage=TUTOR_STATE_EXPLAINING_CONCEPT,
            recommended_next_action=resp.suggested_next_action or "Show Me an Example",
        )
        return {
            "session": updated,
            "messages": self.memory.list_messages(updated["id"], student_id),
            "resumed": False,
        }

    def show_worked_example(
        self, student: Dict[str, Any], session_id: int
    ) -> Dict[str, Any]:
        """Steps 5–6: Present a clear worked example + relevant visualization when appropriate."""
        student_id = int(student["id"])
        session = self.memory.get_session(session_id, student_id)
        _, unit, topic = self._resolve_topic(
            student_id, session["subject"], session["topic_id"], session["topic_name"]
        )
        context = self.memory.build_compact_context(session_id, student_id)
        prior_mistakes = self.lesson_service.get_prior_mistakes_for_topic(
            student_id, session["subject"], topic.topic_id, topic.name
        )

        directive = (
            "Provide ONE clear, grade-appropriate worked example in worked_examples showing step-by-step reasoning, "
            "and include a helpful validated visualization (graph, number line, shape, or transformation) when appropriate for this subject. "
            "Keep explanation brief (2-3 sentences) and set response_type='worked_example' and suggested_next_action='Let Me Try'."
        )
        resp = self.tutor.generate_tutor_turn(
            student=student,
            subject=session["subject"],
            unit=unit,
            topic=topic,
            task_directive=directive,
            teaching_strategy="Worked example",
            session_context=context,
            prior_mistakes=prior_mistakes,
            operation=f"tutor_example_{topic.topic_id}",
            want_visual=True,
        )
        self.memory.append_tutor_message(
            session_id=session_id,
            student_id=student_id,
            content=resp.explanation,
            message_type="worked_example",
            teaching_stage=TUTOR_STATE_SHOWING_EXAMPLE,
            teaching_strategy="Worked example",
            structured_payload=resp.model_dump(mode="json"),
            concept_label=f"Example: {topic.name}",
        )
        updated = self.memory.update_state(
            session_id,
            student_id,
            teaching_stage=TUTOR_STATE_SHOWING_EXAMPLE,
            recommended_next_action="Let Me Try",
        )
        return {"session": updated, "response": resp}

    def show_visual_explanation(
        self, student: Dict[str, Any], session_id: int
    ) -> Dict[str, Any]:
        """Provide a visual math explanation (with local zero-cost fallback if budget/API unavailable)."""
        student_id = int(student["id"])
        session = self.memory.get_session(session_id, student_id)
        _, unit, topic = self._resolve_topic(
            student_id, session["subject"], session["topic_id"], session["topic_name"]
        )
        context = self.memory.build_compact_context(session_id, student_id)

        try:
            directive = (
                "Explain the concept visually! Populate a valid VisualizationSpec (with interactive_preset when applicable) "
                "and explain in 2-3 clear sentences what the student should notice on the visual. "
                "Set response_type='visual_explanation'."
            )
            resp = self.tutor.generate_tutor_turn(
                student=student,
                subject=session["subject"],
                unit=unit,
                topic=topic,
                task_directive=directive,
                teaching_strategy="Visual explanation",
                session_context=context,
                operation=f"tutor_visual_{topic.topic_id}",
                want_visual=True,
            )
        except (LLMSpendLimitExceededError, LLMServiceError):
            local_viz = self.viz.infer_default_visualization(topic.name, session["subject"])
            if local_viz is None:
                raise
            resp = TutorResponseModel(
                response_type="visual_explanation",
                topic_id=topic.topic_id,
                learning_objective=session.get("current_objective") or topic.name,
                teaching_strategy="Visual explanation",
                title=f"Interactive Visual: {topic.name}",
                explanation=(
                    "Use the interactive sliders below to explore how changing parameters shifts and reshapes the visual — "
                    "this runs completely locally with zero API calls!"
                ),
                visualization=local_viz,
                suggested_next_action="Let Me Try",
                grounded_in_materials=False,
                supplemental_knowledge_note="Local interactive visualization generated programmatically.",
            )

        self.memory.append_tutor_message(
            session_id=session_id,
            student_id=student_id,
            content=resp.explanation,
            message_type="visual_explanation",
            teaching_stage=TUTOR_STATE_SHOWING_EXAMPLE,
            teaching_strategy="Visual explanation",
            structured_payload=resp.model_dump(mode="json"),
        )
        updated = self.memory.update_state(
            session_id,
            student_id,
            teaching_stage=TUTOR_STATE_SHOWING_EXAMPLE,
        )
        return {"session": updated, "response": resp}

    def reteach_with_new_strategy(
        self,
        student: Dict[str, Any],
        session_id: int,
        action: str = "explain_again",
    ) -> Dict[str, Any]:
        """Switch to a DIFFERENT teaching strategy whenever a student asks to explain again or more simply."""
        student_id = int(student["id"])
        session = self.memory.get_session(session_id, student_id)
        _, unit, topic = self._resolve_topic(
            student_id, session["subject"], session["topic_id"], session["topic_name"]
        )
        next_strategy = self.strategy.select_next_strategy(
            attempted_strategies=session.get("strategies_attempted") or [],
            requested_action=action,
            learning_preferences=student.get("learning_preferences") or [],
        )
        context = self.memory.build_compact_context(session_id, student_id)
        prior_mistakes = self.lesson_service.get_prior_mistakes_for_topic(
            student_id, session["subject"], topic.topic_id, topic.name
        )

        directive = (
            f"The student asked for another explanation ({action}). Do NOT repeat the previous explanation! "
            f"Teach the exact same concept using a FRESH approach: '{next_strategy}'. "
            "Use simpler numbers, a vivid analogy, or a visual representation as appropriate. Keep it encouraging and concise."
        )
        resp = self.tutor.generate_tutor_turn(
            student=student,
            subject=session["subject"],
            unit=unit,
            topic=topic,
            task_directive=directive,
            teaching_strategy=next_strategy,
            session_context=context,
            prior_mistakes=prior_mistakes,
            operation=f"tutor_reteach_{topic.topic_id}_{next_strategy[:12]}",
            want_visual=(next_strategy == "Visual explanation"),
            use_cache=False,
        )
        resp.teaching_strategy = next_strategy
        self.memory.append_tutor_message(
            session_id=session_id,
            student_id=student_id,
            content=resp.explanation,
            message_type=resp.response_type,
            teaching_stage=TUTOR_STATE_RETEACHING,
            teaching_strategy=next_strategy,
            structured_payload=resp.model_dump(mode="json"),
        )
        updated = self.memory.update_state(
            session_id,
            student_id,
            teaching_stage=TUTOR_STATE_RETEACHING,
            recommended_next_action="Let Me Try",
        )
        return {"session": updated, "response": resp, "strategy": next_strategy}

    def start_practice_check(
        self,
        student: Dict[str, Any],
        session_id: int,
        independent: bool = False,
        different_question: bool = False,
    ) -> Dict[str, Any]:
        """Steps 7 & 11: Present a comprehension check or independent practice question (reusing Phase 3 bank first!)."""
        student_id = int(student["id"])
        session = self.memory.get_session(session_id, student_id)
        _, unit, topic = self._resolve_topic(
            student_id, session["subject"], session["topic_id"], session["topic_name"]
        )

        # Exclude questions already attempted in this session
        past_evidence = self.evidence.get_session_evidence(student_id, session_id)
        used_qids = {e["question_id"] for e in past_evidence if e.get("question_id")}
        if session.get("active_question") and session["active_question"].get("question_id"):
            used_qids.add(session["active_question"]["question_id"])

        # 1. Try reusing a validated cached question from Phase 3 SQLite question bank first ($0 API cost!)
        cached_qs = self.db.find_cached_questions(
            student_id=student_id,
            subject=session["subject"],
            topic_ids=[topic.topic_id],
            exclude_question_uids=used_qids,
            limit=5,
        )
        active_q_dict: Optional[Dict[str, Any]] = None
        if cached_qs:
            c = cached_qs[0]
            active_q_dict = {
                "question_id": c["question_id"],
                "question_text": c["question_text"],
                "question_type": c["question_type"],
                "answer_options": list(c.get("answer_options") or []),
                "correct_answer": c["correct_answer"],
                "accepted_alternative_answers": list(c.get("accepted_alternative_answers") or []),
                "hint": c.get("hint") or "Break the problem into one small step at a time.",
                "explanation": c.get("explanation") or "",
                "step_by_step_solution": list(c.get("step_by_step_solution") or []),
                "is_independent_practice": bool(independent),
                "attempt_count": 0,
                "from_question_bank": True,
            }
            tutor_msg = (
                "Here is an independent practice question from your curriculum bank — try solving it on your own!"
                if independent
                else "Quick check to make sure this concept feels solid! Give this one a try."
            )
            resp = TutorResponseModel(
                response_type="practice_question",
                topic_id=topic.topic_id,
                learning_objective=session.get("current_objective") or topic.name,
                teaching_strategy="Practice-based learning",
                title="Independent Practice" if independent else "Quick Comprehension Check",
                explanation=tutor_msg,
                suggested_next_action="Submit Answer",
                grounded_in_materials=True,
            )
        else:
            # 2. Generate a fresh structured practice question via TutorService
            context = self.memory.build_compact_context(session_id, student_id)
            kind_label = (
                "an independent practice question (slightly fresh numbers, no answer given away)"
                if independent
                else "one short, friendly comprehension-check question"
            )
            avoid_note = (
                " Make it a brand-new problem with different numbers than the previous question."
                if different_question
                else ""
            )
            directive = (
                f"Generate {kind_label} inside 'practice_question' for this topic.{avoid_note} "
                "Provide clear answer_options (for multiple_choice) or a clean numerical/expression correct_answer, "
                "plus a gentle 'hint' and 'step_by_step_solution'. Set response_type='practice_question'."
            )
            resp = self.tutor.generate_tutor_turn(
                student=student,
                subject=session["subject"],
                unit=unit,
                topic=topic,
                task_directive=directive,
                teaching_strategy="Practice-based learning",
                session_context=context,
                operation=f"tutor_practice_{topic.topic_id}",
                use_cache=not different_question,
            )
            pq = resp.practice_question
            if pq is None or not pq.question_text.strip():
                raise ValidationError(
                    "Could not generate a valid practice question right now. Please click Retry."
                )
            qid = make_question_id(student_id, session["subject"], topic.topic_id, pq.question_text)
            active_q_dict = {
                "question_id": qid,
                "question_text": pq.question_text,
                "question_type": pq.question_type,
                "answer_options": list(pq.answer_options),
                "correct_answer": pq.correct_answer,
                "accepted_alternative_answers": list(pq.accepted_alternative_answers),
                "hint": pq.hint or resp.hint or "Look closely at the key rule we just discussed.",
                "explanation": pq.explanation or "",
                "step_by_step_solution": list(pq.step_by_step_solution),
                "is_independent_practice": bool(independent),
                "attempt_count": 0,
                "from_question_bank": False,
            }

        next_stage = (
            TUTOR_STATE_INDEPENDENT_PRACTICE if independent else TUTOR_STATE_WAITING_FOR_ANSWER
        )
        self.memory.append_tutor_message(
            session_id=session_id,
            student_id=student_id,
            content=resp.explanation,
            message_type="practice_question",
            teaching_stage=next_stage,
            teaching_strategy="Practice-based learning",
            structured_payload=resp.model_dump(mode="json"),
        )
        updated = self.memory.update_state(
            session_id,
            student_id,
            teaching_stage=next_stage,
            active_question=active_q_dict,
            active_hint_level=0,
            solution_revealed=False,
            recommended_next_action="Submit Answer",
        )
        return {"session": updated, "question": active_q_dict, "response": resp}

    def request_socratic_hint(
        self, student: Dict[str, Any], session_id: int
    ) -> Dict[str, Any]:
        """Provide ONE gentle Socratic hint at a time without revealing the final answer."""
        student_id = int(student["id"])
        session = self.memory.get_session(session_id, student_id)
        active_q = session.get("active_question")
        if not active_q:
            raise ValidationError("There is no active practice problem to hint on right now.")

        hint_level = int(session.get("active_hint_level", 0)) + 1
        total_hints = int(session.get("total_hints_used", 0)) + 1

        # Level 1 hint comes directly from the question's built-in hint ($0 API cost!)
        if hint_level == 1 and active_q.get("hint"):
            resp = TutorResponseModel(
                response_type="hint",
                topic_id=session["topic_id"],
                learning_objective=session.get("current_objective") or session["topic_name"],
                teaching_strategy="Guided problem-solving",
                title="Hint #1 — Let's Break It Down",
                explanation=str(active_q["hint"]),
                socratic_prompt="What do you get when you apply that first step?",
                suggested_next_action="Try Answering",
                grounded_in_materials=True,
            )
        else:
            # Deeper Socratic nudge (or next step from step_by_step_solution without final answer!)
            steps = list(active_q.get("step_by_step_solution") or [])
            if len(steps) >= hint_level and hint_level < len(steps):
                resp = TutorResponseModel(
                    response_type="hint",
                    topic_id=session["topic_id"],
                    learning_objective=session.get("current_objective") or session["topic_name"],
                    teaching_strategy="Guided problem-solving",
                    title=f"Hint #{hint_level} — Next Small Step",
                    explanation=f"Here's the next stepping stone: **{steps[hint_level - 1]}**",
                    socratic_prompt="Can you finish the next step from here?",
                    suggested_next_action="Try Answering",
                    grounded_in_materials=True,
                )
            else:
                _, unit, topic = self._resolve_topic(
                    student_id, session["subject"], session["topic_id"], session["topic_name"]
                )
                context = self.memory.build_compact_context(session_id, student_id)
                directive = (
                    f"Give Socratic hint #{hint_level} for the ACTIVE PRACTICE PROBLEM. "
                    "Ask what the student notices, break off ONE small sub-step, and DO NOT reveal the final answer! "
                    "Set response_type='hint'."
                )
                resp = self.tutor.generate_tutor_turn(
                    student=student,
                    subject=session["subject"],
                    unit=unit,
                    topic=topic,
                    task_directive=directive,
                    teaching_strategy="Guided problem-solving",
                    session_context=context,
                    active_problem=active_q["question_text"],
                    operation=f"tutor_hint_{session['topic_id']}_l{hint_level}",
                    hide_final_answer=True,
                    use_cache=False,
                )

        self.memory.append_tutor_message(
            session_id=session_id,
            student_id=student_id,
            content=resp.explanation,
            message_type="hint",
            teaching_stage=TUTOR_STATE_PROVIDING_HINT,
            teaching_strategy="Guided problem-solving",
            structured_payload=resp.model_dump(mode="json"),
        )
        updated = self.memory.update_state(
            session_id,
            student_id,
            teaching_stage=TUTOR_STATE_PROVIDING_HINT,
            active_hint_level=hint_level,
            total_hints_used=total_hints,
        )
        return {"session": updated, "response": resp}

    def reveal_full_solution(
        self, student: Dict[str, Any], session_id: int
    ) -> Dict[str, Any]:
        """Explicitly show complete step-by-step solution (strictly disabled during active Diagnostic Assessment)."""
        student_id = int(student["id"])
        if self.db.has_active_diagnostic_assessment(student_id):
            raise ValidationError(
                "Show Full Solution is disabled while you have an active Diagnostic Assessment in progress."
            )
        session = self.memory.get_session(session_id, student_id)
        active_q = session.get("active_question")
        if not active_q:
            raise ValidationError("No active practice question to show a solution for.")

        steps = list(active_q.get("step_by_step_solution") or [])
        steps_md = "\n".join(f"{i}. {s}" for i, s in enumerate(steps, start=1)) if steps else active_q.get("explanation", "")
        body = (
            f"Here is the complete step-by-step walkthrough:\n\n{steps_md}\n\n"
            f"**Final Answer:** `{active_q['correct_answer']}`"
        )
        resp = TutorResponseModel(
            response_type="worked_example",
            topic_id=session["topic_id"],
            learning_objective=session.get("current_objective") or session["topic_name"],
            teaching_strategy="Worked example",
            title="Full Step-by-Step Solution",
            explanation=body,
            socratic_prompt="Now that you've seen the steps, would you like to try a similar question with new numbers?",
            suggested_next_action="Give Me Another Question",
            grounded_in_materials=True,
        )
        self.memory.append_tutor_message(
            session_id=session_id,
            student_id=student_id,
            content=body,
            message_type="worked_example",
            teaching_stage=TUTOR_STATE_EVALUATING_ANSWER,
            teaching_strategy="Worked example",
            structured_payload=resp.model_dump(mode="json"),
        )
        updated = self.memory.update_state(
            session_id,
            student_id,
            solution_revealed=True,
            teaching_stage=TUTOR_STATE_EVALUATING_ANSWER,
            recommended_next_action="Give Me Another Question",
        )
        return {"session": updated, "response": resp}

    def submit_practice_answer(
        self,
        student: Dict[str, Any],
        session_id: int,
        student_answer: str,
    ) -> Dict[str, Any]:
        """Steps 8–10: Evaluate answer locally via Phase 3 AnswerEvaluator, record evidence, and give tailored feedback."""
        student_id = int(student["id"])
        session = self.memory.get_session(session_id, student_id)
        active_q = session.get("active_question")
        if not active_q:
            raise ValidationError("There is no active practice question right now.")

        cleaned_answer = (student_answer or "").strip()
        if not cleaned_answer:
            raise ValidationError("Please enter or select an answer first.")

        self.memory.append_student_message(
            session_id=session_id,
            student_id=student_id,
            content=f"My answer: {cleaned_answer}",
            teaching_stage=session["teaching_stage"],
            message_type="student_answer",
        )

        # Build a QuestionModel for Phase 3 AnswerEvaluator (uses SymPy/deterministic first — $0 API cost!)
        qm = QuestionModel(
            question_id=active_q.get("question_id", "tutor_q"),
            student_id=student_id,
            subject=session["subject"],
            unit_id=session.get("unit_id", ""),
            unit_name=session.get("unit_name", ""),
            topic_id=session["topic_id"],
            topic_name=session["topic_name"],
            learning_objective=session.get("current_objective") or session["topic_name"],
            question_type=active_q.get("question_type", "short_answer"),
            question_text=active_q["question_text"],
            answer_options=list(active_q.get("answer_options") or []),
            correct_answer=active_q["correct_answer"],
            accepted_alternative_answers=list(active_q.get("accepted_alternative_answers") or []),
            explanation=active_q.get("explanation") or "",
            step_by_step_solution=list(active_q.get("step_by_step_solution") or []),
        )
        eval_res = self.evaluator.evaluate(
            question=qm,
            student_answer=cleaned_answer,
            grade_level=str(student.get("grade_level", "Grade 8")),
        )

        attempt_num = int(active_q.get("attempt_count", 0)) + 1
        active_q["attempt_count"] = attempt_num
        hint_used = int(session.get("active_hint_level", 0)) > 0
        solution_viewed = bool(session.get("solution_revealed", False))

        ev_record = self.evidence.record_attempt(
            student_id=student_id,
            session_id=session_id,
            subject=session["subject"],
            unit_id=session.get("unit_id", ""),
            topic_id=session["topic_id"],
            topic_name=session["topic_name"],
            question_id=qm.question_id,
            question_text=qm.question_text,
            question_type=qm.question_type,
            student_answer=cleaned_answer,
            correct_answer=qm.correct_answer,
            is_correct=eval_res.is_correct,
            hint_used=hint_used,
            solution_viewed=solution_viewed,
            attempt_number=attempt_num,
            evaluation_method=eval_res.evaluation_method,
            misconception_note=eval_res.detected_error_hint or "",
        )

        is_independent_stage = bool(active_q.get("is_independent_practice"))
        if eval_res.is_correct:
            support_note = (
                "You solved that completely independently!"
                if ev_record["independent_correct"]
                else "Nice job getting there with guided support! Try one more on your own to lock it in."
            )
            extra_expl = f"\n\n{qm.explanation}" if qm.explanation else ""
            feedback_text = f"**Correct!** {support_note}{extra_expl}"
            next_action = (
                "Complete Lesson"
                if (is_independent_stage and ev_record["independent_correct"])
                else ("Independent Practice" if not is_independent_stage else "Give Me Another Question")
            )
            resp = TutorResponseModel(
                response_type="answer_feedback",
                topic_id=session["topic_id"],
                learning_objective=session.get("current_objective") or session["topic_name"],
                teaching_strategy="Practice-based learning",
                title="Great Work!",
                explanation=feedback_text,
                suggested_next_action=next_action,
                grounded_in_materials=True,
            )
            # Clear active question once solved so student chooses next step cleanly
            updated_q = None
            next_stage = TUTOR_STATE_EVALUATING_ANSWER
        else:
            mistake_hint = ""
            if eval_res.detected_error_hint == "sign_error":
                mistake_hint = "Watch your positive/negative signs carefully — it looks like a sign slip!"
            elif eval_res.detected_error_hint == "inequality_sign_not_reversed":
                mistake_hint = "Remember: when multiplying or dividing both sides of an inequality by a negative number, flip the inequality sign!"
            else:
                mistake_hint = eval_res.feedback or "Not quite yet — take another look at the rule and give it another try!"

            resp = TutorResponseModel(
                response_type="misconception_correction",
                topic_id=session["topic_id"],
                learning_objective=session.get("current_objective") or session["topic_name"],
                teaching_strategy="Guided problem-solving",
                title="Almost There — Let's Check Together",
                explanation=mistake_hint,
                socratic_prompt="Would you like a gentle hint, a simpler explanation, or to try again?",
                suggested_next_action="Give Me a Hint",
                grounded_in_materials=True,
            )
            updated_q = active_q
            next_stage = TUTOR_STATE_WAITING_FOR_ANSWER

        self.memory.append_tutor_message(
            session_id=session_id,
            student_id=student_id,
            content=resp.explanation,
            message_type=resp.response_type,
            teaching_stage=next_stage,
            teaching_strategy=resp.teaching_strategy,
            structured_payload=resp.model_dump(mode="json"),
        )
        updated = self.memory.update_state(
            session_id,
            student_id,
            teaching_stage=next_stage,
            active_question=updated_q,
            recommended_next_action=resp.suggested_next_action,
        )
        return {
            "session": updated,
            "evaluation": eval_res,
            "evidence": ev_record,
            "response": resp,
        }

    def handle_i_understand(
        self, student: Dict[str, Any], session_id: int
    ) -> Dict[str, Any]:
        """Progress naturally through the lesson — NEVER complete a topic without practice evidence!"""
        student_id = int(student["id"])
        session = self.memory.get_session(session_id, student_id)
        stage = session["teaching_stage"]

        if stage in (TUTOR_STATE_TOPIC_SELECTED, TUTOR_STATE_EXPLAINING_CONCEPT):
            return self.show_worked_example(student, session_id)
        if stage in (TUTOR_STATE_SHOWING_EXAMPLE, TUTOR_STATE_RETEACHING):
            return self.start_practice_check(student, session_id, independent=False)

        # Require actual practice evidence before completing a lesson
        ev_check = self.evidence.has_practice_evidence_to_advance(student_id, session_id)
        if ev_check["needs_independent_check"]:
            return self.start_practice_check(student, session_id, independent=True)

        summary = self.complete_lesson(student, session_id)
        return {"session": self.memory.get_session(session_id, student_id), "summary": summary}

    def ask_contextual_question(
        self,
        student: Dict[str, Any],
        session_id: int,
        question_text: str,
    ) -> Dict[str, Any]:
        """Answer a student's contextual question chronologically WITHOUT clearing lesson progress."""
        student_id = int(student["id"])
        cleaned = (question_text or "").strip()
        if not cleaned:
            raise ValidationError("Please type a question first.")

        session = self.memory.get_session(session_id, student_id)
        _, unit, topic = self._resolve_topic(
            student_id, session["subject"], session["topic_id"], session["topic_name"]
        )

        # Append student's question chronologically
        self.memory.append_student_message(
            session_id=session_id,
            student_id=student_id,
            content=cleaned,
            teaching_stage=session["teaching_stage"],
            message_type="student_question",
        )

        context = self.memory.build_compact_context(session_id, student_id)
        active_q = session.get("active_question")
        active_prob_text = active_q["question_text"] if active_q else ""
        want_visual = any(
            kw in cleaned.lower()
            for kw in ("graph", "visual", "plot", "picture", "diagram", "number line", "shape", "draw")
        )
        asking_for_help_on_active = bool(active_q) and any(
            kw in cleaned.lower() for kw in ("answer", "solve", "how do i", "help", "stuck")
        )

        directive = (
            "Answer the student's follow-up question directly, clearly, and encouragingly in the context of the current lesson. "
            "Do NOT reset the lesson. If there is an active practice problem and the student asks how to solve it, "
            "use Socratic guidance and give a gentle step hint instead of revealing the final answer."
        )
        resp = self.tutor.generate_tutor_turn(
            student=student,
            subject=session["subject"],
            unit=unit,
            topic=topic,
            task_directive=directive,
            teaching_strategy="Visual explanation" if want_visual else "Step-by-step explanation",
            session_context=context,
            student_message=cleaned,
            active_problem=active_prob_text,
            operation=f"tutor_qa_{topic.topic_id}",
            want_visual=want_visual,
            hide_final_answer=asking_for_help_on_active,
            use_cache=False,
        )

        # Preserve the exact current teaching stage & active question!
        self.memory.append_tutor_message(
            session_id=session_id,
            student_id=student_id,
            content=resp.explanation,
            message_type=resp.response_type,
            teaching_stage=session["teaching_stage"],
            teaching_strategy=resp.teaching_strategy,
            structured_payload=resp.model_dump(mode="json"),
        )
        updated = self.memory.get_session(session_id, student_id)
        return {"session": updated, "response": resp}

    def complete_lesson(
        self,
        student: Dict[str, Any],
        session_id: int,
        study_seconds: Optional[int] = None,
    ) -> LessonSummaryModel:
        """Steps 12–13: Mark session complete and return an honest LessonSummaryModel + next recommendation."""
        student_id = int(student["id"])
        updated = self.memory.mark_completed(
            session_id=session_id,
            student_id=student_id,
            study_seconds=study_seconds,
        )
        next_rec = self.lesson_service.get_recommended_next_topic(
            student_id=student_id,
            subject=updated["subject"],
            exclude_topic_id=updated["topic_id"],
        )
        return self.evidence.build_lesson_summary(
            student_id=student_id,
            session=updated,
            recommended_next=next_rec,
        )

    def get_lesson_summary(
        self, student: Dict[str, Any], session_id: int
    ) -> LessonSummaryModel:
        student_id = int(student["id"])
        session = self.memory.get_session(session_id, student_id)
        next_rec = self.lesson_service.get_recommended_next_topic(
            student_id=student_id,
            subject=session["subject"],
            exclude_topic_id=session["topic_id"],
        )
        return self.evidence.build_lesson_summary(
            student_id=student_id,
            session=session,
            recommended_next=next_rec,
        )

    @staticmethod
    def get_stage_progress(teaching_stage: str) -> float:
        """Return 0.0..1.0 visual progress fraction for the lesson progress bar."""
        mapping = {
            TUTOR_STATE_TOPIC_SELECTED: 0.12,
            TUTOR_STATE_EXPLAINING_CONCEPT: 0.28,
            TUTOR_STATE_SHOWING_EXAMPLE: 0.48,
            TUTOR_STATE_RETEACHING: 0.42,
            TUTOR_STATE_CHECKING_UNDERSTANDING: 0.64,
            TUTOR_STATE_WAITING_FOR_ANSWER: 0.64,
            TUTOR_STATE_PROVIDING_HINT: 0.68,
            TUTOR_STATE_EVALUATING_ANSWER: 0.78,
            TUTOR_STATE_INDEPENDENT_PRACTICE: 0.86,
            TUTOR_STATE_LESSON_COMPLETED: 1.0,
            TUTOR_STATE_SESSION_PAUSED: 0.50,
        }
        return mapping.get(teaching_stage, 0.25)

    @staticmethod
    def get_contextual_actions(
        session: Dict[str, Any],
        has_active_diagnostic: bool = False,
        ready_to_complete: bool = False,
    ) -> List[str]:
        """Return ONLY contextually relevant quick actions for the current teaching stage."""
        stage = session.get("teaching_stage", TUTOR_STATE_EXPLAINING_CONCEPT)
        has_active_q = bool(session.get("active_question"))

        if session.get("session_status") == TUTOR_SESSION_STATUS_COMPLETED or stage == TUTOR_STATE_LESSON_COMPLETED:
            return ["Next Topic", "Give Me Another Question", "Take a Break"]

        if has_active_q:
            actions = ["Give Me a Hint", "Explain More Simply", "Show Me a Graph"]
            if not has_active_diagnostic and int(session.get("active_hint_level", 0)) >= 1:
                actions.append("Show Full Solution")
            elif not has_active_diagnostic:
                actions.append("Show Full Solution")
            actions.append("Take a Break")
            return actions

        if stage in (TUTOR_STATE_TOPIC_SELECTED, TUTOR_STATE_EXPLAINING_CONCEPT):
            return [
                "I Understand",
                "Show Me an Example",
                "Show Me a Graph",
                "Explain Again",
                "Explain More Simply",
                "Take a Break",
            ]

        if stage in (TUTOR_STATE_SHOWING_EXAMPLE, TUTOR_STATE_RETEACHING):
            return [
                "Let Me Try",
                "Show Me a Graph",
                "Explain Again",
                "Explain More Simply",
                "Take a Break",
            ]

        # EVALUATING_ANSWER (after solving a comprehension or independent practice question)
        actions = ["Give Me Another Question"]
        if ready_to_complete:
            actions.insert(0, "Next Topic")
        else:
            actions.insert(0, "Let Me Try")
        actions.extend(["Show Me an Example", "Take a Break"])
        return actions
