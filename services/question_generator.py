"""RAG-grounded, batched, cached, and validated assessment question generator."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from config import QUESTION_BATCH_SIZE, QUESTION_FORMAT_PRESETS
from database.db_manager import DatabaseManager
from models.assessment_models import (
    QuestionBatchLLMResponse,
    QuestionModel,
    compute_question_text_hash,
    make_question_id,
)
from models.curriculum_models import CurriculumAnalysisModel, TopicModel, UnitModel
from prompts.assessment_prompts import (
    QUESTION_GENERATION_SYSTEM_PROMPT,
    build_question_generation_prompt,
)
from services.curriculum_service import CurriculumConsentError
from services.llm_service import GroqLLMService, LLMServiceError
from services.question_validator import QuestionValidator
from services.retrieval_service import RetrievalService
from services.student_service import NotFoundError, ValidationError


class QuestionGenerator:
    """Generates original, validated, curriculum-grounded questions using RAG and Groq."""

    def __init__(
        self,
        db_manager: DatabaseManager,
        llm_service: GroqLLMService,
        retrieval_service: Optional[RetrievalService] = None,
        validator: Optional[QuestionValidator] = None,
        batch_size: int = QUESTION_BATCH_SIZE,
    ) -> None:
        self.db = db_manager
        self.llm = llm_service
        self.retrieval = retrieval_service
        self.validator = validator or QuestionValidator()
        self.batch_size = max(1, int(batch_size))

    @staticmethod
    def build_balanced_plan(
        curriculum: CurriculumAnalysisModel,
        selected_unit_ids: Optional[Sequence[str]],
        selected_topic_ids: Optional[Sequence[str]],
        question_count: int,
        difficulty_setting: str,
        question_format: str,
    ) -> Tuple[List[Dict[str, Any]], List[Tuple[UnitModel, TopicModel]]]:
        """Distribute requested questions evenly across selected topics and allowed types."""
        unit_filter = set(selected_unit_ids or [])
        topic_filter = set(selected_topic_ids or [])

        eligible_pairs: List[Tuple[UnitModel, TopicModel]] = []
        for unit in curriculum.units:
            if unit_filter and unit.unit_id not in unit_filter:
                continue
            for topic in unit.topics:
                if topic.outside_exam_syllabus:
                    continue
                if topic_filter and topic.topic_id not in topic_filter:
                    continue
                eligible_pairs.append((unit, topic))

        if not eligible_pairs:
            raise ValidationError(
                "No eligible curriculum topics matched your selection. "
                "Ensure the subject curriculum has active topics."
            )

        allowed_types = QUESTION_FORMAT_PRESETS.get(
            question_format, QUESTION_FORMAT_PRESETS["Mixed (Recommended)"]
        )

        # Balanced difficulty cycling when "Automatically selected"
        auto_difficulties = ["Beginner", "Intermediate", "Advanced"]
        plan: List[Dict[str, Any]] = []

        for idx in range(int(question_count)):
            unit, topic = eligible_pairs[idx % len(eligible_pairs)]
            qtype = allowed_types[idx % len(allowed_types)]
            if difficulty_setting == "Automatically selected":
                diff = (
                    topic.difficulty_level
                    if idx < len(eligible_pairs)
                    else auto_difficulties[idx % len(auto_difficulties)]
                )
            else:
                diff = difficulty_setting

            obj = (
                topic.learning_objectives[idx % len(topic.learning_objectives)]
                if topic.learning_objectives
                else f"Demonstrate understanding of {topic.name}"
            )
            plan.append(
                {
                    "slot_index": idx,
                    "unit_id": unit.unit_id,
                    "unit_name": unit.name,
                    "topic_id": topic.topic_id,
                    "topic_name": topic.name,
                    "learning_objective": obj,
                    "difficulty_level": diff,
                    "question_type": qtype,
                }
            )

        return plan, eligible_pairs

    @staticmethod
    def _plan_fingerprint(
        student_id: int,
        subject: str,
        mode: str,
        plan: List[Dict[str, Any]],
    ) -> str:
        raw = json.dumps(
            {
                "student_id": int(student_id),
                "subject": subject,
                "mode": mode,
                "slots": [
                    (s["topic_id"], s["difficulty_level"], s["question_type"])
                    for s in plan
                ],
            },
            sort_keys=True,
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]

    def _retrieve_topic_excerpts(
        self,
        student_id: int,
        subject: str,
        batch_specs: List[Dict[str, Any]],
        subject_docs: Sequence[Dict[str, Any]],
        max_total_chars: int = 3800,
    ) -> List[Dict[str, Any]]:
        """Retrieve concise, token-efficient grounded excerpts via RAG (with SQLite fallback)."""
        excerpts: List[Dict[str, Any]] = []
        seen_chunks = set()
        total_chars = 0

        if self.retrieval is not None:
            unique_topics = list(dict.fromkeys(s["topic_name"] for s in batch_specs))
            for topic_name in unique_topics[:3]:
                if total_chars >= max_total_chars or len(excerpts) >= 5:
                    break
                try:
                    res = self.retrieval.retrieve(
                        student_id=student_id,
                        query=f"{subject} {topic_name}",
                        subject=subject,
                        top_k=2,
                    )
                    for hit in res.get("results") or []:
                        if hit.chunk_id in seen_chunks or len(excerpts) >= 5:
                            continue
                        remaining = max_total_chars - total_chars
                        if remaining < 200:
                            break
                        snippet = hit.text[: min(750, remaining)]
                        seen_chunks.add(hit.chunk_id)
                        total_chars += len(snippet)
                        excerpts.append(
                            {
                                "document_id": hit.document_id,
                                "document_name": hit.document_name,
                                "unit_chapter": hit.unit_chapter,
                                "page_number": hit.page_number,
                                "material_type": hit.material_type,
                                "is_answer_key": hit.is_answer_key,
                                "text": snippet,
                            }
                        )
                except Exception:
                    continue

        # Fallback if Chroma has not indexed docs yet: use brief grounded excerpts from readable SQLite docs
        if not excerpts:
            for doc in subject_docs[:2]:
                if doc.get("requires_ocr") or not (doc.get("extracted_text") or "").strip():
                    continue
                remaining = max_total_chars - total_chars
                if remaining < 200:
                    break
                snippet = str(doc["extracted_text"])[: min(1400, remaining)]
                total_chars += len(snippet)
                excerpts.append(
                    {
                        "document_id": int(doc["id"]),
                        "document_name": str(doc["original_filename"]),
                        "unit_chapter": str(doc.get("unit_chapter") or ""),
                        "page_number": 1 if doc.get("page_count") else None,
                        "material_type": str(doc.get("material_type") or ""),
                        "is_answer_key": bool(doc.get("is_answer_key")),
                        "text": snippet,
                    }
                )
        return excerpts

    def generate_assessment_questions(
        self,
        student: Dict[str, Any],
        curriculum: CurriculumAnalysisModel,
        mode: str,
        selected_unit_ids: Optional[Sequence[str]],
        selected_topic_ids: Optional[Sequence[str]],
        question_count: int,
        difficulty_setting: str = "Automatically selected",
        question_format: str = "Mixed (Recommended)",
        on_progress: Optional[Callable[[str, float], None]] = None,
    ) -> Dict[str, Any]:
        """Assemble validated questions via cache reuse + batched RAG/Groq generation."""
        student_id = int(student["id"])
        subject = curriculum.subject

        plan, eligible_pairs = self.build_balanced_plan(
            curriculum=curriculum,
            selected_unit_ids=selected_unit_ids,
            selected_topic_ids=selected_topic_ids,
            question_count=question_count,
            difficulty_setting=difficulty_setting,
            question_format=question_format,
        )

        allowed_topic_ids = {t.topic_id for _, t in eligible_pairs}
        topic_lookup = {t.topic_id: (u, t) for u, t in eligible_pairs}
        subject_docs = self.db.list_documents(student_id=student_id, subject=subject)
        allowed_sources = [
            {
                "document_id": int(d["id"]),
                "document_name": str(d["original_filename"]),
                "unit_chapter": str(d.get("unit_chapter") or ""),
                "material_type": str(d.get("material_type") or ""),
                "page_count": d.get("page_count"),
            }
            for d in subject_docs
            if not d.get("requires_ocr")
        ]

        # Exclude previously seen diagnostic questions on retakes
        seen_diagnostic_ids: Set[str] = (
            self.db.get_seen_diagnostic_question_ids(student_id, subject)
            if mode == "Diagnostic Assessment"
            else set()
        )

        # 1. Reuse validated cached questions from SQLite question bank first (saves Groq API quota!)
        cached_pool = self.db.find_cached_questions(
            student_id=student_id,
            subject=subject,
            topic_ids=list(allowed_topic_ids),
            question_types=QUESTION_FORMAT_PRESETS.get(question_format),
            difficulty_level=difficulty_setting,
            exclude_question_uids=seen_diagnostic_ids,
            limit=max(question_count * 2, 30),
        )

        selected_questions: List[QuestionModel] = []
        used_ids: Set[str] = set(seen_diagnostic_ids)
        seen_hashes: Set[str] = set()
        unfilled_slots: List[Dict[str, Any]] = []

        for slot in plan:
            matched_cached = None
            for cand in cached_pool:
                qid = cand["question_id"]
                if qid in used_ids:
                    continue
                if (
                    cand["topic_id"] == slot["topic_id"]
                    and cand["question_type"] == slot["question_type"]
                    and (
                        difficulty_setting == "Automatically selected"
                        or cand["difficulty_level"] == slot["difficulty_level"]
                    )
                ):
                    matched_cached = cand
                    break

            if matched_cached is not None:
                qm = QuestionModel.model_validate(matched_cached)
                selected_questions.append(qm)
                used_ids.add(qm.question_id)
                seen_hashes.add(compute_question_text_hash(qm.question_text))
            else:
                unfilled_slots.append(slot)

        if not unfilled_slots:
            if on_progress is not None:
                on_progress("Loaded validated questions from local question bank!", 1.0)
            return {
                "questions": selected_questions[:question_count],
                "insufficient_topics": [],
                "warnings": [],
                "reused_count": len(selected_questions),
                "generated_count": 0,
            }

        # 2. Enforce parent/authorized-user consent before invoking Groq for remaining questions
        if not student.get("ai_consent_granted"):
            raise CurriculumConsentError(
                "Parent or authorized user consent is required before generating new questions with Groq."
            )

        plan_fp = self._plan_fingerprint(student_id, subject, mode, unfilled_slots)
        existing_ckpts = self.db.get_assessment_gen_checkpoints(
            student_id, subject, plan_fp
        )

        # Partition unfilled slots into batches
        batches: List[List[Dict[str, Any]]] = [
            unfilled_slots[i : i + self.batch_size]
            for i in range(0, len(unfilled_slots), self.batch_size)
        ]

        insufficient_topics: List[str] = []
        warnings: List[str] = []
        newly_generated: List[QuestionModel] = []

        for b_idx, batch_specs in enumerate(batches):
            if on_progress is not None:
                on_progress(
                    f"Generating & validating questions (batch {b_idx + 1} of {len(batches)})...",
                    (b_idx + 0.3) / max(1, len(batches)),
                )

            # Resume from saved checkpoint if previous run partially succeeded before a rate limit
            if b_idx in existing_ckpts:
                restored = self.db.get_questions_by_ids(existing_ckpts[b_idx], student_id)
                for r_dict in restored:
                    qm = QuestionModel.model_validate(r_dict)
                    if qm.question_id not in used_ids:
                        newly_generated.append(qm)
                        used_ids.add(qm.question_id)
                        seen_hashes.add(compute_question_text_hash(qm.question_text))
                continue

            valid_batch, batch_insuff, batch_warn = self._generate_and_validate_batch(
                student=student,
                subject=subject,
                batch_specs=batch_specs,
                topic_lookup=topic_lookup,
                allowed_topic_ids=allowed_topic_ids,
                subject_docs=subject_docs,
                allowed_sources=allowed_sources,
                seen_hashes=seen_hashes,
                avoid_texts=[q.question_text for q in (selected_questions + newly_generated)],
                batch_key=f"{plan_fp}_b{b_idx}",
            )

            for t in batch_insuff:
                if t not in insufficient_topics:
                    insufficient_topics.append(t)
            for w in batch_warn:
                if w not in warnings:
                    warnings.append(w)

            batch_saved_ids: List[str] = []
            for qm in valid_batch:
                saved = self._persist_question(qm)
                newly_generated.append(saved)
                used_ids.add(saved.question_id)
                seen_hashes.add(compute_question_text_hash(saved.question_text))
                batch_saved_ids.append(saved.question_id)

            if batch_saved_ids:
                self.db.save_assessment_gen_checkpoint(
                    student_id=student_id,
                    subject=subject,
                    plan_fingerprint=plan_fp,
                    batch_index=b_idx,
                    question_ids=batch_saved_ids,
                )

        self.db.clear_assessment_gen_checkpoints(student_id, subject)

        all_questions = (selected_questions + newly_generated)[:question_count]
        if not all_questions:
            raise ValidationError(
                "Could not generate valid assessment questions from the available materials. "
                "Check Developer Tools logs or upload additional study materials."
            )

        if on_progress is not None:
            on_progress("Questions validated and ready!", 1.0)

        return {
            "questions": all_questions,
            "insufficient_topics": insufficient_topics,
            "warnings": warnings,
            "reused_count": len(selected_questions),
            "generated_count": len(newly_generated),
        }

    def _generate_and_validate_batch(
        self,
        student: Dict[str, Any],
        subject: str,
        batch_specs: List[Dict[str, Any]],
        topic_lookup: Dict[str, Tuple[UnitModel, TopicModel]],
        allowed_topic_ids: Set[str],
        subject_docs: Sequence[Dict[str, Any]],
        allowed_sources: List[Dict[str, Any]],
        seen_hashes: Set[str],
        avoid_texts: List[str],
        batch_key: str,
    ) -> Tuple[List[QuestionModel], List[str], List[str]]:
        """Generate a batch, validate every question, and regenerate ONLY rejected slots once."""
        student_id = int(student["id"])
        excerpts = self._retrieve_topic_excerpts(
            student_id, subject, batch_specs, subject_docs
        )

        valid_questions: List[QuestionModel] = []
        insufficient_topics: List[str] = []
        warnings: List[str] = []
        pending_specs = list(batch_specs)

        for regen_round in range(2):  # Initial generation + at most 1 targeted regeneration for invalid slots
            if not pending_specs:
                break

            prompt = build_question_generation_prompt(
                subject=subject,
                grade_level=str(student.get("grade_level", "Grade 8")),
                curriculum_framework=str(student.get("curriculum", "")),
                learning_preferences=list(student.get("learning_preferences") or []),
                question_specs=pending_specs,
                retrieved_excerpts=excerpts,
                allowed_sources=allowed_sources,
                avoid_question_texts=avoid_texts + [q.question_text for q in valid_questions],
            )

            try:
                call_res = self.llm.generate_structured_json(
                    system_prompt=QUESTION_GENERATION_SYSTEM_PROMPT,
                    user_prompt=prompt,
                    response_model=QuestionBatchLLMResponse,
                    operation=f"question_gen_{batch_key}_r{regen_round}",
                    use_cache=(regen_round == 0),
                )
            except LLMServiceError as exc:
                self.db.log_question_generation(
                    student_id=student_id,
                    subject=subject,
                    status="failed",
                    requested_count=len(pending_specs),
                    valid_count=len(valid_questions),
                    rejected_count=0,
                    error_message=str(exc),
                    batch_key=batch_key,
                )
                raise

            batch_payload: QuestionBatchLLMResponse = call_res.data
            insufficient_topics.extend(batch_payload.insufficient_topics)
            warnings.extend(batch_payload.warnings)

            rejected_specs: List[Dict[str, Any]] = []
            rejection_reasons: List[str] = []

            for idx, spec in enumerate(pending_specs):
                if idx >= len(batch_payload.questions):
                    rejected_specs.append(spec)
                    rejection_reasons.append("LLM returned fewer questions than requested.")
                    continue

                qm = batch_payload.questions[idx]
                qm.student_id = student_id
                qm.subject = subject
                # Enforce canonical unit/topic IDs from the curriculum plan
                if qm.topic_id not in allowed_topic_ids:
                    qm.topic_id = spec["topic_id"]
                unit_obj, topic_obj = topic_lookup[qm.topic_id]
                qm.unit_id = unit_obj.unit_id
                qm.unit_name = unit_obj.name
                qm.topic_name = topic_obj.name
                if not qm.learning_objective:
                    qm.learning_objective = spec["learning_objective"]
                qm.question_id = make_question_id(
                    student_id, subject, qm.topic_id, qm.question_text
                )

                is_ok, notes = self.validator.validate_question(
                    question=qm,
                    allowed_topic_ids=allowed_topic_ids,
                    allowed_docs=subject_docs,
                    seen_hashes=seen_hashes,
                )
                if is_ok:
                    valid_questions.append(qm)
                    seen_hashes.add(compute_question_text_hash(qm.question_text))
                else:
                    rejected_specs.append(spec)
                    rejection_reasons.extend(notes)

            self.db.log_question_generation(
                student_id=student_id,
                subject=subject,
                status="partial" if rejected_specs else "success",
                requested_count=len(pending_specs),
                valid_count=len(pending_specs) - len(rejected_specs),
                rejected_count=len(rejected_specs),
                error_message="; ".join(rejection_reasons[:5]),
                batch_key=f"{batch_key}_r{regen_round}",
                details={"rejection_notes": rejection_reasons[:10]},
            )
            pending_specs = rejected_specs

        return valid_questions, insufficient_topics, warnings

    def generate_similar_question(
        self,
        student: Dict[str, Any],
        curriculum: CurriculumAnalysisModel,
        original_question: QuestionModel,
        avoid_texts: Optional[List[str]] = None,
    ) -> QuestionModel:
        """Generate ONE fresh similar practice question targeting the same topic and difficulty."""
        student_id = int(student["id"])
        if not student.get("ai_consent_granted"):
            raise CurriculumConsentError(
                "Parent or authorized user consent is required before generating a similar question."
            )

        topic_lookup: Dict[str, Tuple[UnitModel, TopicModel]] = {}
        for u in curriculum.units:
            for t in u.topics:
                topic_lookup[t.topic_id] = (u, t)

        if original_question.topic_id not in topic_lookup:
            raise NotFoundError("Topic could not be found in the current curriculum.")

        unit_obj, topic_obj = topic_lookup[original_question.topic_id]
        spec = [
            {
                "slot_index": 0,
                "unit_id": unit_obj.unit_id,
                "unit_name": unit_obj.name,
                "topic_id": topic_obj.topic_id,
                "topic_name": topic_obj.name,
                "learning_objective": original_question.learning_objective
                or f"Practice {topic_obj.name}",
                "difficulty_level": original_question.difficulty_level,
                "question_type": original_question.question_type,
            }
        ]
        subject_docs = self.db.list_documents(
            student_id=student_id, subject=curriculum.subject
        )
        allowed_sources = [
            {
                "document_id": int(d["id"]),
                "document_name": str(d["original_filename"]),
                "unit_chapter": str(d.get("unit_chapter") or ""),
                "material_type": str(d.get("material_type") or ""),
                "page_count": d.get("page_count"),
            }
            for d in subject_docs
            if not d.get("requires_ocr")
        ]

        avoid = list(avoid_texts or []) + [original_question.question_text]
        seen_hashes = {compute_question_text_hash(t) for t in avoid}

        valid, _, _ = self._generate_and_validate_batch(
            student=student,
            subject=curriculum.subject,
            batch_specs=spec,
            topic_lookup=topic_lookup,
            allowed_topic_ids={topic_obj.topic_id},
            subject_docs=subject_docs,
            allowed_sources=allowed_sources,
            seen_hashes=seen_hashes,
            avoid_texts=avoid,
            batch_key=f"similar_{original_question.question_id}",
        )
        if not valid:
            raise ValidationError(
                "Could not generate a valid similar practice question right now. Please try again."
            )
        return self._persist_question(valid[0])

    def _persist_question(self, qm: QuestionModel) -> QuestionModel:
        data = qm.model_dump()
        data["question_hash"] = compute_question_text_hash(qm.question_text)
        saved = self.db.save_question(data)
        return QuestionModel.model_validate(saved)
