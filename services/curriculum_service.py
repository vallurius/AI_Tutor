"""AI Curriculum Analysis, caching, batching, grounding, and user-edit preservation service."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from config import (
    CURRICULUM_ANALYSIS_VERSION,
    CURRICULUM_STATUS_FAILED,
    CURRICULUM_STATUS_IN_PROGRESS,
    CURRICULUM_STATUS_INSUFFICIENT,
    CURRICULUM_STATUS_OUTDATED,
    CURRICULUM_STATUS_READY,
    GROQ_MAX_INPUT_CHARS_PER_BATCH,
    GROQ_MAX_REQUESTS_PER_ANALYSIS,
    STATUS_PENDING_OCR,
)
from database.db_manager import DatabaseManager
from models.curriculum_models import (
    CurriculumAnalysisModel,
    CurriculumLLMResponse,
    DefinitionItem,
    FormulaItem,
    PrerequisiteItem,
    SourceReference,
    SubtopicModel,
    TopicModel,
    UnitModel,
    make_stable_id,
)
from prompts.curriculum_prompts import (
    CURRICULUM_SYSTEM_PROMPT,
    build_batch_analysis_prompt,
    build_merge_curriculum_prompt,
)
from services.llm_service import GroqLLMService, LLMServiceError
from services.student_service import NotFoundError, ServiceError, ValidationError


class CurriculumConsentError(ServiceError):
    """Raised when parent or authorized user consent has not been granted for external Groq AI."""


def _norm_key(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


class CurriculumService:
    """Generates, validates, caches, merges, and edits structured AI curricula per subject."""

    def __init__(
        self,
        db_manager: DatabaseManager,
        llm_service: GroqLLMService,
        analysis_version: str = CURRICULUM_ANALYSIS_VERSION,
        max_chars_per_batch: int = GROQ_MAX_INPUT_CHARS_PER_BATCH,
        max_requests_per_analysis: int = GROQ_MAX_REQUESTS_PER_ANALYSIS,
    ) -> None:
        self.db = db_manager
        self.llm = llm_service
        self.analysis_version = analysis_version
        self.max_chars_per_batch = max(2000, int(max_chars_per_batch))
        self.max_requests_per_analysis = max(1, int(max_requests_per_analysis))

    # ------------------------------------------------------------------
    # Fingerprinting & Cache Freshness
    # ------------------------------------------------------------------

    def compute_document_fingerprint(
        self, student: Dict[str, Any], subject: str, docs: Sequence[Dict[str, Any]]
    ) -> str:
        """Compute deterministic fingerprint over subject documents and academic context."""
        doc_records = sorted(
            [
                {
                    "id": int(d["id"]),
                    "hash": str(d["content_hash"]),
                    "unit": str(d.get("unit_chapter") or ""),
                    "type": str(d.get("material_type") or ""),
                    "requires_ocr": bool(d.get("requires_ocr", False)),
                }
                for d in docs
            ],
            key=lambda item: (item["id"], item["hash"]),
        )
        payload = {
            "version": self.analysis_version,
            "subject": subject,
            "grade_level": student.get("grade_level", ""),
            "curriculum": student.get("curriculum", ""),
            "documents": doc_records,
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()

    def get_curriculum(
        self, student_id: int, subject: str
    ) -> Optional[CurriculumAnalysisModel]:
        """Fetch persisted curriculum analysis for a student and subject."""
        return self.db.get_curriculum_analysis(student_id=student_id, subject=subject)

    def list_curriculum_summaries(self, student_id: int) -> List[Dict[str, Any]]:
        """List lightweight curriculum status summaries across a student's subjects."""
        return self.db.list_curriculum_summaries(student_id)

    def get_aggregate_curriculum_metrics(self, student_id: int) -> Dict[str, Any]:
        """Compute total units, topics, subtopics, and estimated study hours across subjects."""
        summaries = self.db.list_curriculum_summaries(student_id)
        total_units = sum(s["unit_count"] for s in summaries)
        total_topics = sum(s["topic_count"] for s in summaries)
        total_subtopics = sum(s["subtopic_count"] for s in summaries)
        total_minutes = sum(s["total_study_minutes"] for s in summaries)
        return {
            "total_units": total_units,
            "total_topics": total_topics,
            "total_subtopics": total_subtopics,
            "total_study_minutes": total_minutes,
            "estimated_study_hours": round(total_minutes / 60.0, 1),
            "summaries_by_subject": {s["subject"]: s for s in summaries},
        }

    # ------------------------------------------------------------------
    # Batch Building (Full-Coverage, Not Top-K Only)
    # ------------------------------------------------------------------

    def _build_material_batches(
        self, readable_docs: Sequence[Dict[str, Any]]
    ) -> List[List[Dict[str, Any]]]:
        """Partition all readable document pages into character-budgeted batches."""
        page_items: List[Dict[str, Any]] = []
        for doc in readable_docs:
            pages = list(doc.get("extracted_pages") or [])
            is_ak = bool(doc.get("is_answer_key")) or (
                str(doc.get("material_type", "")).strip().lower() == "answer key"
            )
            if pages:
                for p in pages:
                    text = str(p.get("text") or "").strip()
                    if not text:
                        continue
                    page_items.append(
                        {
                            "document_id": int(doc["id"]),
                            "document_name": str(doc["original_filename"]),
                            "material_type": str(doc["material_type"]),
                            "unit_chapter": str(doc.get("unit_chapter") or ""),
                            "page_number": p.get("page"),
                            "is_answer_key": is_ak,
                            "text": text,
                        }
                    )
            else:
                text = str(doc.get("extracted_text") or "").strip()
                if text:
                    page_items.append(
                        {
                            "document_id": int(doc["id"]),
                            "document_name": str(doc["original_filename"]),
                            "material_type": str(doc["material_type"]),
                            "unit_chapter": str(doc.get("unit_chapter") or ""),
                            "page_number": None,
                            "is_answer_key": is_ak,
                            "text": text,
                        }
                    )

        # Split any single oversized page cleanly so it never blows up a batch budget
        normalized_items: List[Dict[str, Any]] = []
        max_single = max(1500, self.max_chars_per_batch - 1500)
        for item in page_items:
            txt = item["text"]
            if len(txt) <= max_single:
                normalized_items.append(item)
            else:
                for start in range(0, len(txt), max_single):
                    piece = txt[start : start + max_single].strip()
                    if piece:
                        cloned = dict(item)
                        cloned["text"] = piece
                        normalized_items.append(cloned)

        batches: List[List[Dict[str, Any]]] = []
        current_batch: List[Dict[str, Any]] = []
        current_chars = 0

        for item in normalized_items:
            item_len = len(item["text"]) + 200
            if current_batch and (current_chars + item_len) > self.max_chars_per_batch:
                batches.append(current_batch)
                current_batch = []
                current_chars = 0
            current_batch.append(item)
            current_chars += item_len

        if current_batch:
            batches.append(current_batch)

        return batches

    # ------------------------------------------------------------------
    # Citation Grounding & Multi-Batch Deterministic Merge
    # ------------------------------------------------------------------

    @staticmethod
    def _ground_source_references(
        curriculum: CurriculumAnalysisModel,
        allowed_docs: Sequence[Dict[str, Any]],
    ) -> CurriculumAnalysisModel:
        """Strip any ungrounded citations and verify document IDs, names, and page bounds."""
        by_id: Dict[int, Dict[str, Any]] = {int(d["id"]): d for d in allowed_docs}
        by_name: Dict[str, Dict[str, Any]] = {
            _norm_key(d["original_filename"]): d for d in allowed_docs
        }

        for unit in curriculum.units:
            for topic in unit.topics:
                grounded_refs: List[SourceReference] = []
                seen = set()

                for ref in topic.source_references:
                    matched: Optional[Dict[str, Any]] = None
                    if ref.document_id is not None and int(ref.document_id) in by_id:
                        matched = by_id[int(ref.document_id)]
                    elif _norm_key(ref.document_name) in by_name:
                        matched = by_name[_norm_key(ref.document_name)]

                    if matched is None:
                        # Reject fabricated or cross-student document citation
                        continue

                    page_num = ref.page_number
                    max_pages = matched.get("page_count")
                    if page_num is not None and max_pages is not None:
                        if page_num < 1 or page_num > int(max_pages):
                            page_num = None

                    dedup_key = (int(matched["id"]), page_num)
                    if dedup_key in seen:
                        continue
                    seen.add(dedup_key)

                    grounded_refs.append(
                        SourceReference(
                            document_id=int(matched["id"]),
                            document_name=str(matched["original_filename"]),
                            unit_chapter=str(
                                matched.get("unit_chapter") or ref.unit_chapter or ""
                            ),
                            page_number=page_num,
                            material_type=str(
                                matched.get("material_type") or ref.material_type or ""
                            ),
                            excerpt_note=ref.excerpt_note,
                        )
                    )

                topic.source_references = grounded_refs
                topic.assessment_status = "Not Assessed"

        return curriculum

    @staticmethod
    def _local_merge_batches(
        batch_responses: Sequence[CurriculumLLMResponse],
    ) -> CurriculumLLMResponse:
        """Deterministically merge overlapping units and topics across multiple batch outputs."""
        merged_units_map: Dict[str, UnitModel] = {}
        unit_order: List[str] = []
        summaries: List[str] = []
        inconsistencies: List[str] = []
        warnings: List[str] = []
        all_insufficient = True

        for resp in batch_responses:
            if resp.summary.strip():
                summaries.append(resp.summary.strip())
            if not resp.insufficient_materials:
                all_insufficient = False
            for item in resp.inconsistencies:
                if item not in inconsistencies:
                    inconsistencies.append(item)
            for item in resp.material_gaps_or_warnings:
                if item not in warnings:
                    warnings.append(item)

            for unit in resp.units:
                u_key = _norm_key(unit.name)
                if u_key not in merged_units_map:
                    merged_units_map[u_key] = UnitModel(
                        name=unit.name,
                        description=unit.description,
                        display_order=len(unit_order) + 1,
                        topics=[],
                    )
                    unit_order.append(u_key)
                target_unit = merged_units_map[u_key]
                if not target_unit.description and unit.description:
                    target_unit.description = unit.description

                existing_topics = {_norm_key(t.name): t for t in target_unit.topics}
                for topic in unit.topics:
                    t_key = _norm_key(topic.name)
                    if t_key not in existing_topics:
                        cloned = topic.model_copy(deep=True)
                        target_unit.topics.append(cloned)
                        existing_topics[t_key] = cloned
                    else:
                        tgt = existing_topics[t_key]
                        # Merge unique subtopics, objectives, concepts, formulas, prerequisites, sources
                        sub_seen = {_norm_key(s.name) for s in tgt.subtopics}
                        for s in topic.subtopics:
                            if _norm_key(s.name) not in sub_seen:
                                tgt.subtopics.append(s)
                                sub_seen.add(_norm_key(s.name))

                        for field_name in (
                            "learning_objectives",
                            "key_concepts",
                            "available_practice_materials",
                            "related_topics",
                        ):
                            existing_vals = list(getattr(tgt, field_name))
                            seen_vals = {_norm_key(v) for v in existing_vals}
                            for v in getattr(topic, field_name):
                                if _norm_key(v) not in seen_vals:
                                    existing_vals.append(v)
                                    seen_vals.add(_norm_key(v))
                            setattr(tgt, field_name, existing_vals)

                        def_seen = {_norm_key(d.term) for d in tgt.definitions}
                        for d in topic.definitions:
                            if _norm_key(d.term) not in def_seen:
                                tgt.definitions.append(d)
                                def_seen.add(_norm_key(d.term))

                        form_seen = {_norm_key(f.expression) for f in tgt.important_formulas}
                        for f in topic.important_formulas:
                            if _norm_key(f.expression) not in form_seen:
                                tgt.important_formulas.append(f)
                                form_seen.add(_norm_key(f.expression))

                        pr_seen = {_norm_key(p.name) for p in tgt.prerequisites}
                        for p in topic.prerequisites:
                            if _norm_key(p.name) not in pr_seen:
                                tgt.prerequisites.append(p)
                                pr_seen.add(_norm_key(p.name))

                        src_seen = {
                            (r.document_id, _norm_key(r.document_name), r.page_number)
                            for r in tgt.source_references
                        }
                        for r in topic.source_references:
                            key = (r.document_id, _norm_key(r.document_name), r.page_number)
                            if key not in src_seen:
                                tgt.source_references.append(r)
                                src_seen.add(key)

        units = [merged_units_map[k] for k in unit_order]
        order = 1
        for u_idx, unit in enumerate(units, start=1):
            unit.display_order = u_idx
            for topic in unit.topics:
                topic.suggested_learning_order = order
                order += 1

        return CurriculumLLMResponse(
            summary=" ".join(summaries[:2]).strip(),
            insufficient_materials=all_insufficient and not units,
            inconsistencies=inconsistencies,
            material_gaps_or_warnings=warnings,
            units=units,
        )

    @staticmethod
    def _preserve_manual_edits(
        fresh: CurriculumAnalysisModel,
        previous: Optional[CurriculumAnalysisModel],
    ) -> CurriculumAnalysisModel:
        """Preserve manually edited topics, syllabus exclusions, and manually added topics."""
        if previous is None:
            return fresh

        fresh.assign_stable_ids()
        previous.assign_stable_ids()

        # Index user-edited topics from previous curriculum by topic_id and normalized name
        edited_by_id: Dict[str, Tuple[UnitModel, TopicModel]] = {}
        edited_by_name: Dict[str, Tuple[UnitModel, TopicModel]] = {}
        manual_topics: List[Tuple[UnitModel, TopicModel]] = []

        for prev_unit in previous.units:
            for prev_topic in prev_unit.topics:
                if prev_topic.is_user_edited or prev_topic.outside_exam_syllabus:
                    edited_by_id[prev_topic.topic_id] = (prev_unit, prev_topic)
                    edited_by_name[_norm_key(prev_topic.name)] = (prev_unit, prev_topic)
                if prev_topic.content_origin == "manual":
                    manual_topics.append((prev_unit, prev_topic))

        if not edited_by_id and not manual_topics:
            return fresh

        preserved_ids = set()
        for unit in fresh.units:
            updated_topics: List[TopicModel] = []
            for topic in unit.topics:
                match_pair = edited_by_id.get(topic.topic_id) or edited_by_name.get(
                    _norm_key(topic.name)
                )
                if match_pair is not None:
                    _, prev_topic = match_pair
                    preserved_ids.add(prev_topic.topic_id)
                    # Preserve user's approved fields while allowing newly discovered sources to merge
                    merged_topic = prev_topic.model_copy(deep=True)
                    existing_src = {
                        (r.document_id, _norm_key(r.document_name), r.page_number)
                        for r in merged_topic.source_references
                    }
                    for new_ref in topic.source_references:
                        k = (
                            new_ref.document_id,
                            _norm_key(new_ref.document_name),
                            new_ref.page_number,
                        )
                        if k not in existing_src:
                            merged_topic.source_references.append(new_ref)
                            existing_src.add(k)
                    updated_topics.append(merged_topic)
                else:
                    updated_topics.append(topic)
            unit.topics = updated_topics

        # Re-attach any user-edited or manually added topics that weren't in the fresh AI output
        units_by_name = {_norm_key(u.name): u for u in fresh.units}
        all_to_keep = list(edited_by_id.values()) + manual_topics
        for prev_unit, prev_topic in all_to_keep:
            if prev_topic.topic_id in preserved_ids:
                continue
            preserved_ids.add(prev_topic.topic_id)
            u_key = _norm_key(prev_unit.name)
            if u_key not in units_by_name:
                new_unit = UnitModel(
                    unit_id=prev_unit.unit_id,
                    name=prev_unit.name,
                    description=prev_unit.description,
                    display_order=len(fresh.units) + 1,
                    topics=[],
                    is_user_edited=prev_unit.is_user_edited,
                )
                fresh.units.append(new_unit)
                units_by_name[u_key] = new_unit
            units_by_name[u_key].topics.append(prev_topic.model_copy(deep=True))

        return fresh

    # ------------------------------------------------------------------
    # Main Curriculum Analysis Pipeline
    # ------------------------------------------------------------------

    def analyze_subject_curriculum(
        self,
        student_id: int,
        subject: str,
        force_regenerate: bool = False,
        on_stage: Optional[Callable[[str, float], None]] = None,
    ) -> CurriculumAnalysisModel:
        """Analyze uploaded study materials for a subject and store a validated structured curriculum."""
        student = self.db.get_student(student_id)
        if student is None:
            raise NotFoundError("Selected student profile was not found.")

        subject_docs = self.db.list_documents(student_id=student_id, subject=subject)
        fingerprint = self.compute_document_fingerprint(student, subject, subject_docs)
        previous = self.db.get_curriculum_analysis(student_id=student_id, subject=subject)

        # Return cached curriculum immediately when documents & settings are unchanged
        if (
            not force_regenerate
            and previous is not None
            and previous.curriculum_status == CURRICULUM_STATUS_READY
            and previous.document_fingerprint == fingerprint
        ):
            if on_stage is not None:
                on_stage("Loaded up-to-date curriculum from local cache.", 1.0)
            return previous

        readable_docs = [
            d
            for d in subject_docs
            if not d.get("requires_ocr")
            and d.get("processing_status") != STATUS_PENDING_OCR
            and (d.get("extracted_text") or "").strip()
        ]
        pending_ocr_docs = [
            d
            for d in subject_docs
            if d.get("requires_ocr") or d.get("processing_status") == STATUS_PENDING_OCR
        ]
        pending_ocr_names = [d["original_filename"] for d in pending_ocr_docs]

        # Handle insufficient / unreadable materials cleanly without inventing topics
        if not readable_docs:
            warnings: List[str] = []
            if not subject_docs:
                warnings.append(
                    f"No study materials have been uploaded for {subject} yet."
                )
            if pending_ocr_names:
                warnings.append(
                    "Uploaded files currently require OCR before AI analysis can read them: "
                    + ", ".join(pending_ocr_names)
                )
            insufficient = CurriculumAnalysisModel(
                student_id=student_id,
                subject=subject,
                curriculum_status=CURRICULUM_STATUS_INSUFFICIENT,
                analysis_version=self.analysis_version,
                document_fingerprint=fingerprint,
                summary=(
                    f"Insufficient readable study materials for {subject}. "
                    "Upload a text-based PDF, DOCX, or TXT file to generate a structured curriculum."
                ),
                material_gaps_or_warnings=warnings,
                units=[],
            )
            insufficient = self._preserve_manual_edits(insufficient, previous)
            return self.db.save_curriculum_analysis(insufficient)

        # Verify explicit parent/authorized-user consent before sending any content to Groq
        if not student.get("ai_consent_granted"):
            raise CurriculumConsentError(
                "Parent or authorized user consent is required before sending academic "
                "study material excerpts to Groq for AI Curriculum Analysis."
            )

        batches = self._build_material_batches(readable_docs)
        total_batches = len(batches)
        if total_batches == 0:
            raise ValidationError("No readable text content was available to analyze.")

        # Respect configurable request budget
        needs_merge_call = total_batches > 1
        max_batches_allowed = (
            max(1, self.max_requests_per_analysis - 1)
            if needs_merge_call
            else self.max_requests_per_analysis
        )
        truncated_budget = False
        if total_batches > max_batches_allowed:
            batches = batches[:max_batches_allowed]
            total_batches = len(batches)
            truncated_budget = True

        # Check saved intermediate checkpoints for resumable analysis
        existing_checkpoints = self.db.get_analysis_checkpoints(
            student_id=student_id,
            subject=subject,
            document_fingerprint=fingerprint,
        )
        if force_regenerate:
            self.db.clear_analysis_checkpoints(student_id, subject)
            existing_checkpoints = {}

        if previous is None:
            self.db.set_curriculum_status(
                student_id, subject, CURRICULUM_STATUS_IN_PROGRESS
            )

        batch_models: List[CurriculumLLMResponse] = []
        total_steps = total_batches + (1 if total_batches > 1 else 0) + 1

        try:
            for b_idx, batch_items in enumerate(batches):
                if on_stage is not None:
                    on_stage(
                        f"Analyzing study materials (batch {b_idx + 1} of {total_batches})...",
                        (b_idx + 0.3) / total_steps,
                    )

                if b_idx in existing_checkpoints:
                    cached_batch = CurriculumLLMResponse.model_validate(
                        existing_checkpoints[b_idx]
                    )
                    batch_models.append(cached_batch)
                    continue

                prompt = build_batch_analysis_prompt(
                    subject=subject,
                    grade_level=str(student.get("grade_level", "Grade 8")),
                    curriculum_framework=str(student.get("curriculum", "")),
                    batch_items=batch_items,
                    batch_index=b_idx,
                    total_batches=total_batches,
                    pending_ocr_filenames=pending_ocr_names,
                )

                result = self.llm.generate_structured_json(
                    system_prompt=CURRICULUM_SYSTEM_PROMPT,
                    user_prompt=prompt,
                    response_model=CurriculumLLMResponse,
                    operation=f"curriculum_batch_{b_idx + 1}",
                    use_cache=not force_regenerate,
                )
                validated_batch: CurriculumLLMResponse = result.data
                batch_models.append(validated_batch)

                # Save intermediate checkpoint immediately for crash/rate-limit recovery
                self.db.save_analysis_checkpoint(
                    student_id=student_id,
                    subject=subject,
                    document_fingerprint=fingerprint,
                    batch_index=b_idx,
                    total_batches=total_batches,
                    batch_result=validated_batch.model_dump(),
                )

            # Consolidate batches
            if len(batch_models) == 1:
                consolidated = batch_models[0]
            else:
                if on_stage is not None:
                    on_stage(
                        "Merging overlapping topics and ordering learning path...",
                        (total_batches + 0.4) / total_steps,
                    )
                allowed_sources_summary = [
                    {
                        "document_id": int(d["id"]),
                        "document_name": str(d["original_filename"]),
                        "unit_chapter": str(d.get("unit_chapter") or ""),
                        "material_type": str(d["material_type"]),
                        "page_count": d.get("page_count"),
                    }
                    for d in readable_docs
                ]
                merge_prompt = build_merge_curriculum_prompt(
                    subject=subject,
                    grade_level=str(student.get("grade_level", "Grade 8")),
                    curriculum_framework=str(student.get("curriculum", "")),
                    batch_results=[m.model_dump() for m in batch_models],
                    allowed_sources=allowed_sources_summary,
                    pending_ocr_filenames=pending_ocr_names,
                )
                try:
                    merge_res = self.llm.generate_structured_json(
                        system_prompt=CURRICULUM_SYSTEM_PROMPT,
                        user_prompt=merge_prompt,
                        response_model=CurriculumLLMResponse,
                        operation="curriculum_merge",
                        use_cache=not force_regenerate,
                    )
                    consolidated = merge_res.data
                except LLMServiceError:
                    # Fall back to deterministic merge of already-validated AI batch outputs
                    consolidated = self._local_merge_batches(batch_models)

        except LLMServiceError:
            # Never fabricate fake curriculum on API failure; preserve checkpoints for Retry!
            if previous is None:
                self.db.set_curriculum_status(
                    student_id, subject, CURRICULUM_STATUS_FAILED
                )
            raise

        if on_stage is not None:
            on_stage("Validating source citations and saving curriculum...", 0.92)

        warnings_list = list(consolidated.material_gaps_or_warnings)
        if pending_ocr_names:
            ocr_warning = (
                "Some uploaded materials require OCR and were not included yet: "
                + ", ".join(pending_ocr_names)
            )
            if ocr_warning not in warnings_list:
                warnings_list.append(ocr_warning)
        if truncated_budget:
            warnings_list.append(
                "Analysis reached the configured API request budget per run; "
                "some later pages were not analyzed in this pass."
            )

        final_status = (
            CURRICULUM_STATUS_INSUFFICIENT
            if (consolidated.insufficient_materials or not consolidated.units)
            else CURRICULUM_STATUS_READY
        )

        analysis = CurriculumAnalysisModel(
            student_id=student_id,
            subject=subject,
            curriculum_status=final_status,
            analysis_version=self.analysis_version,
            document_fingerprint=fingerprint,
            summary=consolidated.summary,
            inconsistencies=consolidated.inconsistencies,
            material_gaps_or_warnings=warnings_list,
            units=consolidated.units,
        )

        # Ground all citations strictly against uploaded student documents
        analysis = self._ground_source_references(analysis, readable_docs)
        # Preserve any manually edited or user-added topics
        analysis = self._preserve_manual_edits(analysis, previous)
        analysis.assign_stable_ids()

        saved = self.db.save_curriculum_analysis(analysis)
        self.db.clear_analysis_checkpoints(student_id, subject)

        if on_stage is not None:
            on_stage("Curriculum analysis complete!", 1.0)

        return saved

    # ------------------------------------------------------------------
    # Manual Curriculum Review & Editing (Preserved Across Regenerations)
    # ------------------------------------------------------------------

    def update_topic(
        self,
        student_id: int,
        subject: str,
        topic_id: str,
        name: str,
        description: str,
        difficulty_level: str,
        estimated_study_minutes: int,
        suggested_learning_order: int,
        outside_exam_syllabus: bool,
    ) -> CurriculumAnalysisModel:
        """Edit an existing curriculum topic and mark it user-approved so AI won't overwrite it."""
        cleaned_name = " ".join((name or "").strip().split())
        if not cleaned_name:
            raise ValidationError("Topic name cannot be empty.")

        curriculum = self.db.get_curriculum_analysis(student_id, subject)
        if curriculum is None:
            raise NotFoundError("Curriculum analysis not found for this subject.")

        found = False
        for unit in curriculum.units:
            for topic in unit.topics:
                if topic.topic_id == topic_id:
                    topic.name = cleaned_name
                    topic.description = (description or "").strip()
                    topic.difficulty_level = difficulty_level  # type: ignore[assignment]
                    topic.estimated_study_minutes = max(5, min(600, int(estimated_study_minutes)))
                    topic.suggested_learning_order = max(1, int(suggested_learning_order))
                    topic.outside_exam_syllabus = bool(outside_exam_syllabus)
                    topic.is_user_edited = True
                    found = True
                    break
            if found:
                break

        if not found:
            raise NotFoundError("Requested topic could not be found in this curriculum.")

        return self.db.save_curriculum_analysis(curriculum)

    def add_manual_topic(
        self,
        student_id: int,
        subject: str,
        unit_name: str,
        topic_name: str,
        description: str = "",
        difficulty_level: str = "Intermediate",
        estimated_study_minutes: int = 30,
        learning_objectives: Optional[List[str]] = None,
        prerequisites: Optional[List[str]] = None,
        outside_exam_syllabus: bool = False,
    ) -> CurriculumAnalysisModel:
        """Manually add a missing topic (and unit if needed) and protect it from AI overwrite."""
        clean_unit = " ".join((unit_name or "").strip().split())
        clean_topic = " ".join((topic_name or "").strip().split())
        if not clean_unit:
            raise ValidationError("Please provide a unit name.")
        if not clean_topic:
            raise ValidationError("Please provide a topic name.")

        curriculum = self.db.get_curriculum_analysis(student_id, subject)
        if curriculum is None:
            curriculum = CurriculumAnalysisModel(
                student_id=student_id,
                subject=subject,
                curriculum_status=CURRICULUM_STATUS_READY,
                analysis_version=self.analysis_version,
                summary=f"Custom curriculum for {subject}.",
                units=[],
            )

        target_unit = next(
            (u for u in curriculum.units if _norm_key(u.name) == _norm_key(clean_unit)),
            None,
        )
        if target_unit is None:
            target_unit = UnitModel(
                unit_id=make_stable_id("unit", str(student_id), subject, clean_unit),
                name=clean_unit,
                description="",
                display_order=len(curriculum.units) + 1,
                topics=[],
                is_user_edited=True,
            )
            curriculum.units.append(target_unit)

        existing_orders = [
            t.suggested_learning_order for u in curriculum.units for t in u.topics
        ]
        next_order = (max(existing_orders) + 1) if existing_orders else 1

        new_topic = TopicModel(
            topic_id=make_stable_id(
                "top", str(student_id), subject, target_unit.name, clean_topic
            ),
            name=clean_topic,
            description=(description or "").strip(),
            difficulty_level=difficulty_level,  # type: ignore[arg-type]
            estimated_study_minutes=max(5, min(600, int(estimated_study_minutes))),
            learning_objectives=[
                o.strip() for o in (learning_objectives or []) if o.strip()
            ],
            prerequisites=[
                PrerequisiteItem(name=p.strip(), source="explicit")
                for p in (prerequisites or [])
                if p.strip()
            ],
            suggested_learning_order=next_order,
            assessment_status="Not Assessed",
            content_origin="manual",
            is_user_edited=True,
            outside_exam_syllabus=bool(outside_exam_syllabus),
        )
        target_unit.topics.append(new_topic)
        return self.db.save_curriculum_analysis(curriculum)

    def delete_topic(
        self,
        student_id: int,
        subject: str,
        topic_id: str,
        confirmed: bool = False,
    ) -> CurriculumAnalysisModel:
        """Delete an incorrect topic after explicit confirmation."""
        if not confirmed:
            raise ValidationError("Please confirm before removing a topic.")

        curriculum = self.db.get_curriculum_analysis(student_id, subject)
        if curriculum is None:
            raise NotFoundError("Curriculum analysis not found for this subject.")

        removed = False
        for unit in curriculum.units:
            before = len(unit.topics)
            unit.topics = [t for t in unit.topics if t.topic_id != topic_id]
            if len(unit.topics) < before:
                removed = True
                break

        if not removed:
            raise NotFoundError("Topic not found.")

        # Remove empty units automatically if all topics were deleted
        curriculum.units = [u for u in curriculum.units if u.topics]
        return self.db.save_curriculum_analysis(curriculum)

    def mark_outdated(self, student_id: int, subject: Optional[str] = None) -> int:
        """Mark cached curriculum analysis as outdated."""
        return self.db.mark_curriculum_outdated(student_id=student_id, subject=subject)
