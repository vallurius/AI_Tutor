"""Validated Pydantic schemas for RAG chunks, retrieval results, and structured curricula."""

from __future__ import annotations

import hashlib
import re
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator


def make_stable_id(prefix: str, *parts: str) -> str:
    """Create a deterministic, collision-resistant ID from normalized semantic parts."""
    normalized = "|".join(
        re.sub(r"\s+", " ", (p or "").strip().lower()) for p in parts
    )
    digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:12]
    return f"{prefix}_{digest}"


def _normalize_difficulty(value: Any) -> str:
    raw = str(value or "Intermediate").strip().lower()
    if raw in ("beginner", "easy", "basic", "foundational", "introductory"):
        return "Beginner"
    if raw in ("advanced", "hard", "challenging", "expert"):
        return "Advanced"
    return "Intermediate"


class SourceReference(BaseModel):
    """Grounded citation pointing strictly to an uploaded student document."""

    document_id: Optional[int] = None
    document_name: str
    unit_chapter: str = ""
    page_number: Optional[int] = None
    material_type: str = ""
    excerpt_note: str = ""

    @field_validator("document_name", mode="before")
    @classmethod
    def _clean_doc_name(cls, v: Any) -> str:
        return str(v or "").strip()

    @field_validator("page_number", mode="before")
    @classmethod
    def _coerce_page(cls, v: Any) -> Optional[int]:
        if v is None or v == "":
            return None
        try:
            num = int(v)
            return num if num > 0 else None
        except (TypeError, ValueError):
            return None


class PrerequisiteItem(BaseModel):
    """Prerequisite concept distinguishing explicit material from AI inference."""

    name: str
    source: Literal["explicit", "ai_inferred"] = "ai_inferred"
    reason: str = ""

    @field_validator("name", mode="before")
    @classmethod
    def _clean_name(cls, v: Any) -> str:
        return str(v or "").strip()

    @field_validator("source", mode="before")
    @classmethod
    def _coerce_source(cls, v: Any) -> str:
        raw = str(v or "ai_inferred").strip().lower()
        return "explicit" if raw == "explicit" else "ai_inferred"


class FormulaItem(BaseModel):
    """Important mathematical or scientific formula with optional explanation."""

    expression: str
    description: str = ""

    @field_validator("expression", mode="before")
    @classmethod
    def _clean_expr(cls, v: Any) -> str:
        return str(v or "").strip()


class DefinitionItem(BaseModel):
    """Key term definition extracted from study materials."""

    term: str
    definition: str = ""

    @field_validator("term", mode="before")
    @classmethod
    def _clean_term(cls, v: Any) -> str:
        return str(v or "").strip()


class SubtopicModel(BaseModel):
    """Structured subtopic with a stable ID for future assessments."""

    subtopic_id: str = ""
    name: str
    description: str = ""

    @field_validator("name", mode="before")
    @classmethod
    def _clean_name(cls, v: Any) -> str:
        return str(v or "").strip()


class TopicModel(BaseModel):
    """Structured curriculum topic grounded in student materials."""

    topic_id: str = ""
    name: str
    description: str = ""
    difficulty_level: Literal["Beginner", "Intermediate", "Advanced"] = "Intermediate"
    estimated_study_minutes: int = Field(default=30, ge=5, le=600)
    subtopics: List[SubtopicModel] = Field(default_factory=list)
    learning_objectives: List[str] = Field(default_factory=list)
    key_concepts: List[str] = Field(default_factory=list)
    definitions: List[DefinitionItem] = Field(default_factory=list)
    important_formulas: List[FormulaItem] = Field(default_factory=list)
    prerequisites: List[PrerequisiteItem] = Field(default_factory=list)
    available_practice_materials: List[str] = Field(default_factory=list)
    related_topics: List[str] = Field(default_factory=list)
    source_references: List[SourceReference] = Field(default_factory=list)
    suggested_learning_order: int = Field(default=1, ge=1)
    assessment_status: Literal["Not Assessed"] = "Not Assessed"
    content_origin: Literal["explicit", "ai_inferred", "manual"] = "explicit"
    ai_study_recommendation: str = ""
    is_user_edited: bool = False
    outside_exam_syllabus: bool = False

    @field_validator("name", mode="before")
    @classmethod
    def _clean_name(cls, v: Any) -> str:
        text = str(v or "").strip()
        if not text:
            raise ValueError("Topic name cannot be empty.")
        return text

    @field_validator("difficulty_level", mode="before")
    @classmethod
    def _coerce_diff(cls, v: Any) -> str:
        return _normalize_difficulty(v)

    @field_validator("estimated_study_minutes", mode="before")
    @classmethod
    def _coerce_minutes(cls, v: Any) -> int:
        try:
            mins = int(float(v))
        except (TypeError, ValueError):
            return 30
        return max(5, min(600, mins))

    @field_validator("assessment_status", mode="before")
    @classmethod
    def _enforce_not_assessed(cls, _v: Any) -> str:
        # Phase 2 strictly never assigns mastery scores or assessed states
        return "Not Assessed"

    @field_validator("subtopics", mode="before")
    @classmethod
    def _coerce_subtopics(cls, v: Any) -> List[Any]:
        if not isinstance(v, list):
            return []
        normalized: List[Any] = []
        for item in v:
            if isinstance(item, str) and item.strip():
                normalized.append({"name": item.strip(), "description": ""})
            elif isinstance(item, dict) and str(item.get("name", "")).strip():
                normalized.append(item)
            elif isinstance(item, SubtopicModel):
                normalized.append(item)
        return normalized

    @field_validator("important_formulas", mode="before")
    @classmethod
    def _coerce_formulas(cls, v: Any) -> List[Any]:
        if not isinstance(v, list):
            return []
        normalized: List[Any] = []
        for item in v:
            if isinstance(item, str) and item.strip():
                normalized.append({"expression": item.strip(), "description": ""})
            elif isinstance(item, dict) and str(item.get("expression", "")).strip():
                normalized.append(item)
            elif isinstance(item, FormulaItem):
                normalized.append(item)
        return normalized

    @field_validator("definitions", mode="before")
    @classmethod
    def _coerce_definitions(cls, v: Any) -> List[Any]:
        if not isinstance(v, list):
            return []
        normalized: List[Any] = []
        for item in v:
            if isinstance(item, str) and item.strip():
                if ":" in item:
                    term, desc = item.split(":", 1)
                    normalized.append({"term": term.strip(), "definition": desc.strip()})
                else:
                    normalized.append({"term": item.strip(), "definition": ""})
            elif isinstance(item, dict) and str(item.get("term", "")).strip():
                normalized.append(item)
            elif isinstance(item, DefinitionItem):
                normalized.append(item)
        return normalized

    @field_validator("prerequisites", mode="before")
    @classmethod
    def _coerce_prereqs(cls, v: Any) -> List[Any]:
        if not isinstance(v, list):
            return []
        normalized: List[Any] = []
        for item in v:
            if isinstance(item, str) and item.strip():
                normalized.append({"name": item.strip(), "source": "ai_inferred"})
            elif isinstance(item, dict) and str(item.get("name", "")).strip():
                normalized.append(item)
            elif isinstance(item, PrerequisiteItem):
                normalized.append(item)
        return normalized

    @field_validator("source_references", mode="before")
    @classmethod
    def _coerce_sources(cls, v: Any) -> List[Any]:
        if not isinstance(v, list):
            return []
        normalized: List[Any] = []
        for item in v:
            if isinstance(item, dict) and str(item.get("document_name", "")).strip():
                normalized.append(item)
            elif isinstance(item, SourceReference):
                normalized.append(item)
        return normalized

    @field_validator(
        "learning_objectives",
        "key_concepts",
        "available_practice_materials",
        "related_topics",
        mode="before",
    )
    @classmethod
    def _coerce_str_list(cls, v: Any) -> List[str]:
        if not isinstance(v, list):
            return []
        out: List[str] = []
        seen = set()
        for item in v:
            text = str(item or "").strip()
            if text and text.lower() not in seen:
                seen.add(text.lower())
                out.append(text)
        return out


class UnitModel(BaseModel):
    """Structured curriculum unit grouping related topics."""

    unit_id: str = ""
    name: str
    description: str = ""
    display_order: int = Field(default=1, ge=1)
    topics: List[TopicModel] = Field(default_factory=list)
    is_user_edited: bool = False

    @field_validator("name", mode="before")
    @classmethod
    def _clean_name(cls, v: Any) -> str:
        text = str(v or "").strip()
        if not text:
            raise ValueError("Unit name cannot be empty.")
        return text


class CurriculumLLMResponse(BaseModel):
    """Validated JSON structure returned by Groq for batch or merged curriculum analysis."""

    summary: str = ""
    insufficient_materials: bool = False
    inconsistencies: List[str] = Field(default_factory=list)
    material_gaps_or_warnings: List[str] = Field(default_factory=list)
    units: List[UnitModel] = Field(default_factory=list)

    @field_validator("inconsistencies", "material_gaps_or_warnings", mode="before")
    @classmethod
    def _coerce_warnings(cls, v: Any) -> List[str]:
        if not isinstance(v, list):
            return []
        return [str(x).strip() for x in v if str(x or "").strip()]


class CurriculumAnalysisModel(BaseModel):
    """Full persisted curriculum structure for a student and subject."""

    student_id: int
    subject: str
    curriculum_status: str = "ready"
    analysis_version: str = "1.0"
    document_fingerprint: str = ""
    analyzed_at: str = ""
    summary: str = ""
    inconsistencies: List[str] = Field(default_factory=list)
    material_gaps_or_warnings: List[str] = Field(default_factory=list)
    units: List[UnitModel] = Field(default_factory=list)

    def assign_stable_ids(self) -> "CurriculumAnalysisModel":
        """Ensure every unit, topic, and subtopic has a deterministic stable ID."""
        global_order = 1
        for u_idx, unit in enumerate(self.units, start=1):
            unit.display_order = unit.display_order or u_idx
            if not unit.unit_id:
                unit.unit_id = make_stable_id(
                    "unit", str(self.student_id), self.subject, unit.name
                )
            for topic in unit.topics:
                if not topic.topic_id:
                    topic.topic_id = make_stable_id(
                        "top", str(self.student_id), self.subject, unit.name, topic.name
                    )
                if topic.suggested_learning_order < 1:
                    topic.suggested_learning_order = global_order
                global_order += 1
                for sub in topic.subtopics:
                    if not sub.subtopic_id:
                        sub.subtopic_id = make_stable_id(
                            "sub", topic.topic_id, sub.name
                        )
        return self


class DocumentChunk(BaseModel):
    """Represents a deterministic text chunk with full Phase 2 RAG metadata."""

    chunk_id: str
    text: str
    student_id: int
    subject: str
    unit_chapter: str = ""
    document_id: int
    document_name: str
    material_type: str
    page_number: Optional[int] = None
    content_hash: str
    is_answer_key: bool = False
    chunk_index: int = 0

    def to_chroma_metadata(self) -> Dict[str, Any]:
        """Convert chunk metadata into ChromaDB-safe primitive fields."""
        return {
            "student_id": int(self.student_id),
            "subject": str(self.subject),
            "unit_chapter": str(self.unit_chapter or ""),
            "document_id": int(self.document_id),
            "document_name": str(self.document_name),
            "material_type": str(self.material_type),
            "page_number": int(self.page_number) if self.page_number is not None else -1,
            "chunk_id": str(self.chunk_id),
            "content_hash": str(self.content_hash),
            "is_answer_key": bool(self.is_answer_key),
            "chunk_index": int(self.chunk_index),
        }


class RetrievedChunk(BaseModel):
    """Single semantic search hit returned by RetrievalService."""

    chunk_id: str
    text: str
    relevance_score: float
    distance: float
    student_id: int
    subject: str
    unit_chapter: str = ""
    document_id: int
    document_name: str
    material_type: str
    page_number: Optional[int] = None
    is_answer_key: bool = False
    citation: str = ""
