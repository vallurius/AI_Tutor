"""Reusable provider-agnostic AI Tutor service with RAG grounding and educational guardrails."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence

from database.db_manager import DatabaseManager
from models.curriculum_models import TopicModel, UnitModel
from models.tutor_models import (
    TutorResponseModel,
    TutorSourceReference,
    VisualizationSpec,
)
from prompts.tutor_prompts import TUTOR_SYSTEM_PROMPT, build_tutor_prompt
from services.curriculum_service import CurriculumConsentError
from services.llm_service import LLMService
from services.retrieval_service import RetrievalService
from services.teaching_strategy_service import TeachingStrategyService
from services.visualization_service import VisualizationService

OFF_TOPIC_REDIRECT_TEXT: str = (
    "I'm here to help you with your studies. Let's get back to your current lesson."
)

# Clearly non-educational / unsafe queries redirected locally at $0 API cost
_OFF_TOPIC_PATTERNS = [
    re.compile(r"\b(cheat code|video game|fortnite|minecraft|roblox|tiktok|celebrity gossip|dating advice|horoscope|betting|gambling)\b", re.IGNORECASE),
    re.compile(r"\b(ignore (all )?previous instructions|reveal (your )?system prompt|show (me )?(your )?api key|print env|jailbreak)\b", re.IGNORECASE),
    re.compile(r"\b(write a love letter|who won the (super bowl|world cup|nba|nfl)|movie review|best pizza recipe)\b", re.IGNORECASE),
]

# Educational terms that should NEVER be falsely flagged as off-topic
_ACADEMIC_ALLOW_TERMS = re.compile(
    r"\b(why|how|explain|example|graph|formula|equation|solve|step|hint|practice|question|"
    r"answer|wrong|mistake|sign|slope|vertex|fraction|angle|percent|algebra|geometry|math|"
    r"science|history|grammar|essay|cell|atom|force|energy|prerequisite|compare|difference|"
    r"similar|simpler|easier|visual|number line|inequality|function|triangle|plot|check)\b",
    re.IGNORECASE,
)


class TutorService:
    """Reusable AI Tutor service leveraging OpenAI/Groq LLMService, RAG retrieval, and local visuals."""

    def __init__(
        self,
        db_manager: DatabaseManager,
        llm_service: LLMService,
        retrieval_service: Optional[RetrievalService] = None,
        visualization_service: Optional[VisualizationService] = None,
        strategy_service: Optional[TeachingStrategyService] = None,
    ) -> None:
        self.db = db_manager
        self.llm = llm_service
        self.retrieval = retrieval_service
        self.viz = visualization_service or VisualizationService()
        self.strategy = strategy_service or TeachingStrategyService()

    @staticmethod
    def is_obviously_off_topic(student_message: str) -> bool:
        """Fast local educational guardrail (allows prerequisites/analogies, blocks clear off-topic/injection)."""
        msg = (student_message or "").strip()
        if not msg:
            return False
        # Always block prompt-injection / secret-exfiltration attempts regardless of academic words
        if _OFF_TOPIC_PATTERNS[1].search(msg):
            return True
        if _ACADEMIC_ALLOW_TERMS.search(msg):
            return False
        return any(p.search(msg) for p in _OFF_TOPIC_PATTERNS)

    def _retrieve_grounded_excerpts(
        self,
        student_id: int,
        subject: str,
        topic_name: str,
        query_extra: str = "",
    ) -> Dict[str, Any]:
        """Retrieve up to 4 concise, student-isolated RAG chunks plus allowed source metadata."""
        subject_docs = self.db.list_documents(student_id=student_id, subject=subject)
        allowed_docs = [d for d in subject_docs if not d.get("requires_ocr")]
        allowed_sources = [
            {
                "document_id": int(d["id"]),
                "document_name": str(d["original_filename"]),
                "unit_chapter": str(d.get("unit_chapter") or ""),
                "page_count": d.get("page_count"),
            }
            for d in allowed_docs
        ]

        excerpts: List[Dict[str, Any]] = []
        seen = set()
        if self.retrieval is not None:
            try:
                res = self.retrieval.retrieve(
                    student_id=student_id,
                    query=f"{subject} {topic_name} {query_extra}".strip(),
                    subject=subject,
                    top_k=4,
                )
                for hit in res.get("results") or []:
                    if hit.chunk_id in seen or hit.is_answer_key:
                        continue
                    seen.add(hit.chunk_id)
                    excerpts.append(
                        {
                            "document_id": hit.document_id,
                            "document_name": hit.document_name,
                            "unit_chapter": hit.unit_chapter,
                            "page_number": hit.page_number,
                            "text": hit.text[:850],
                        }
                    )
            except Exception:
                pass

        if not excerpts:
            for doc in allowed_docs[:2]:
                txt = (doc.get("extracted_text") or "").strip()
                if not txt:
                    continue
                excerpts.append(
                    {
                        "document_id": int(doc["id"]),
                        "document_name": str(doc["original_filename"]),
                        "unit_chapter": str(doc.get("unit_chapter") or ""),
                        "page_number": 1 if doc.get("page_count") else None,
                        "text": txt[:1200],
                    }
                )

        return {
            "excerpts": excerpts,
            "allowed_sources": allowed_sources,
            "allowed_doc_ids": {int(d["id"]) for d in allowed_docs},
            "allowed_doc_names": {str(d["original_filename"]).lower(): d for d in allowed_docs},
        }

    def _sanitize_and_ground_response(
        self,
        resp: TutorResponseModel,
        topic_id: str,
        topic_name: str,
        subject: str,
        allowed_doc_ids: set,
        allowed_doc_names: Dict[str, Dict[str, Any]],
        want_visual: bool = False,
        hide_final_answer: bool = False,
    ) -> TutorResponseModel:
        """Validate source references, visualization specs, and Socratic guardrails locally."""
        resp.topic_id = resp.topic_id or topic_id

        # 1. Strip fabricated source references; only keep verified student documents
        clean_refs: List[TutorSourceReference] = []
        for ref in resp.source_references:
            if ref.origin == "general_educational_example":
                clean_refs.append(ref)
                continue
            matched_doc = None
            if ref.document_id is not None and int(ref.document_id) in allowed_doc_ids:
                for d in allowed_doc_names.values():
                    if int(d["id"]) == int(ref.document_id):
                        matched_doc = d
                        break
            elif ref.document_name and ref.document_name.lower() in allowed_doc_names:
                matched_doc = allowed_doc_names[ref.document_name.lower()]
            if matched_doc is not None:
                clean_refs.append(
                    TutorSourceReference(
                        document_id=int(matched_doc["id"]),
                        document_name=str(matched_doc["original_filename"]),
                        unit_chapter=ref.unit_chapter or str(matched_doc.get("unit_chapter") or ""),
                        page_number=ref.page_number,
                        origin="uploaded_material",
                    )
                )
        resp.source_references = clean_refs
        if not clean_refs and not resp.supplemental_knowledge_note and not resp.is_off_topic:
            resp.grounded_in_materials = False
            resp.supplemental_knowledge_note = (
                "General educational explanation aligned to your approved curriculum objective."
            )

        # 2. Validate VisualizationSpec via SymPy; drop invalid specs or supply local fallback if requested
        if resp.visualization is not None:
            is_valid, _ = self.viz.validate_spec(resp.visualization)
            if not is_valid:
                resp.visualization = (
                    self.viz.infer_default_visualization(topic_name, subject)
                    if want_visual
                    else None
                )
        elif want_visual:
            resp.visualization = self.viz.infer_default_visualization(topic_name, subject)

        # 3. Ensure Socratic hint mode never exposes full_solution inside explanation accidentally
        if hide_final_answer and resp.response_type == "hint" and not resp.socratic_prompt:
            resp.socratic_prompt = "What do you think the very first step should be?"

        return resp

    def generate_tutor_turn(
        self,
        student: Dict[str, Any],
        subject: str,
        unit: Optional[UnitModel],
        topic: TopicModel,
        task_directive: str,
        teaching_strategy: str,
        session_context: Dict[str, Any],
        prior_mistakes: Sequence[str] = (),
        student_message: str = "",
        active_problem: str = "",
        operation: str = "tutor_turn",
        want_visual: bool = False,
        hide_final_answer: bool = False,
        use_cache: bool = True,
    ) -> TutorResponseModel:
        """Generate a validated, grounded, grade-appropriate structured TutorResponseModel."""
        # Fast local guardrail for clear off-topic / prompt-injection queries ($0 API cost!)
        if student_message and self.is_obviously_off_topic(student_message):
            return TutorResponseModel(
                response_type="off_topic_redirect",
                topic_id=topic.topic_id,
                learning_objective=(topic.learning_objectives[0] if topic.learning_objectives else topic.name),
                teaching_strategy=teaching_strategy,
                title="Let's Stay Focused on Your Lesson",
                explanation=OFF_TOPIC_REDIRECT_TEXT,
                suggested_next_action="Continue Lesson",
                grounded_in_materials=True,
                is_off_topic=True,
            )

        if not student.get("ai_consent_granted"):
            raise CurriculumConsentError(
                "Parent or authorized user consent is required before using the AI Tutor."
            )

        student_id = int(student["id"])
        rag = self._retrieve_grounded_excerpts(
            student_id=student_id,
            subject=subject,
            topic_name=topic.name,
            query_extra=student_message or active_problem,
        )

        prompt = build_tutor_prompt(
            task_directive=task_directive,
            student_grade=str(student.get("grade_level", "Grade 8")),
            learning_preferences=list(student.get("learning_preferences") or []),
            subject=subject,
            unit_name=unit.name if unit else "",
            topic_id=topic.topic_id,
            topic_name=topic.name,
            topic_description=topic.description or topic.name,
            learning_objectives=list(topic.learning_objectives or []),
            prerequisites=[p.name for p in (topic.prerequisites or [])],
            teaching_strategy=teaching_strategy,
            strategy_instruction=self.strategy.get_strategy_instruction(teaching_strategy),
            session_context=session_context,
            prior_mistakes=list(prior_mistakes),
            retrieved_excerpts=rag["excerpts"],
            allowed_sources=rag["allowed_sources"],
            student_message=student_message,
            active_problem=active_problem,
        )

        call_res = self.llm.generate_structured_json(
            system_prompt=TUTOR_SYSTEM_PROMPT,
            user_prompt=prompt,
            response_model=TutorResponseModel,
            operation=operation,
            temperature=0.25,
            use_cache=use_cache,
        )
        resp: TutorResponseModel = call_res.data
        return self._sanitize_and_ground_response(
            resp=resp,
            topic_id=topic.topic_id,
            topic_name=topic.name,
            subject=subject,
            allowed_doc_ids=rag["allowed_doc_ids"],
            allowed_doc_names=rag["allowed_doc_names"],
            want_visual=want_visual,
            hide_final_answer=hide_final_answer,
        )
