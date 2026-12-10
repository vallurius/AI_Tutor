"""Validated Pydantic schemas for Phase 3 assessments, questions, graphs, mastery, and mistakes."""

from __future__ import annotations

import hashlib
import re
from typing import Any, Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, Field, field_validator

from models.curriculum_models import SourceReference


def make_question_id(student_id: int, subject: str, topic_id: str, question_text: str) -> str:
    """Create a deterministic unique question ID from student, subject, topic, and text."""
    norm = re.sub(r"\s+", " ", (question_text or "").strip().lower())
    raw = f"{int(student_id)}|{subject.strip().lower()}|{topic_id.strip().lower()}|{norm}"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:14]
    return f"q_{digest}"


def compute_question_text_hash(question_text: str) -> str:
    """Normalized SHA-256 fingerprint for detecting duplicate questions."""
    cleaned = re.sub(r"[^a-z0-9]+", " ", (question_text or "").strip().lower()).strip()
    return hashlib.sha256(cleaned.encode("utf-8")).hexdigest()


def _normalize_difficulty(value: Any) -> str:
    raw = str(value or "Intermediate").strip().lower()
    if raw in ("beginner", "easy", "basic", "foundational"):
        return "Beginner"
    if raw in ("advanced", "hard", "challenging"):
        return "Advanced"
    return "Intermediate"


def _normalize_qtype(value: Any) -> str:
    raw = str(value or "multiple_choice").strip().lower().replace("-", "_").replace(" ", "_")
    mapping = {
        "mcq": "multiple_choice",
        "multiple_choice": "multiple_choice",
        "true_false": "true_false",
        "true_or_false": "true_false",
        "boolean": "true_false",
        "fill_in_the_blank": "fill_in_the_blank",
        "fill_blank": "fill_in_the_blank",
        "numerical": "numerical",
        "numeric": "numerical",
        "number": "numerical",
        "short_answer": "short_answer",
        "mathematical_expression": "mathematical_expression",
        "math_expression": "mathematical_expression",
        "expression": "mathematical_expression",
        "graph_based": "graph_based",
        "graph": "graph_based",
    }
    return mapping.get(raw, "multiple_choice")


class GraphFunctionSpec(BaseModel):
    """Programmatic function or inequality curve to plot on a coordinate graph."""

    expression: str
    label: str = ""
    color: str = "#4338CA"
    inequality: Optional[Literal["<", "<=", ">", ">="]] = None

    @field_validator("expression", mode="before")
    @classmethod
    def _clean_expr(cls, v: Any) -> str:
        return str(v or "").strip()

    @field_validator("inequality", mode="before")
    @classmethod
    def _clean_ineq(cls, v: Any) -> Optional[str]:
        if v is None or str(v).strip() == "":
            return None
        s = str(v).strip()
        return s if s in ("<", "<=", ">", ">=") else None


class GraphPointSpec(BaseModel):
    """Explicit point plotted on a coordinate plane or number line."""

    x: float
    y: float = 0.0
    label: str = ""
    hollow: bool = False


class NumberLineIntervalSpec(BaseModel):
    """Single ray or bounded interval plotted on a 1D number line."""

    point: float
    operator: Literal["<", "<=", ">", ">=", "=="] = ">="
    upper_point: Optional[float] = None
    upper_closed: bool = True


class GraphSpec(BaseModel):
    """Validated programmatic specification for generating Plotly visual questions."""

    graph_type: Literal[
        "function",
        "linear",
        "absolute_value",
        "inequality",
        "coordinate_points",
        "number_line",
    ] = "function"
    title: str = "Coordinate Graph"
    x_range: Tuple[float, float] = (-10.0, 10.0)
    y_range: Tuple[float, float] = (-10.0, 10.0)
    x_label: str = "x"
    y_label: str = "y"
    functions: List[GraphFunctionSpec] = Field(default_factory=list)
    points: List[GraphPointSpec] = Field(default_factory=list)
    number_line_intervals: List[NumberLineIntervalSpec] = Field(default_factory=list)

    @field_validator("x_range", "y_range", mode="before")
    @classmethod
    def _coerce_range(cls, v: Any) -> Tuple[float, float]:
        if isinstance(v, (list, tuple)) and len(v) == 2:
            lo, hi = float(v[0]), float(v[1])
            if lo < hi:
                return (lo, hi)
        return (-10.0, 10.0)


class QuestionModel(BaseModel):
    """Structured, validated assessment question persisted in SQLite."""

    question_id: str = ""
    student_id: int = 0
    subject: str = ""
    unit_id: str = ""
    unit_name: str = ""
    topic_id: str = ""
    topic_name: str = ""
    learning_objective: str = ""
    question_type: Literal[
        "multiple_choice",
        "true_false",
        "fill_in_the_blank",
        "numerical",
        "short_answer",
        "mathematical_expression",
        "graph_based",
    ] = "multiple_choice"
    question_text: str
    answer_options: List[str] = Field(default_factory=list)
    correct_answer: str
    accepted_alternative_answers: List[str] = Field(default_factory=list)
    explanation: str = ""
    step_by_step_solution: List[str] = Field(default_factory=list)
    difficulty_level: Literal["Beginner", "Intermediate", "Advanced"] = "Intermediate"
    estimated_completion_seconds: int = Field(default=60, ge=15, le=900)
    hint: str = ""
    common_misconception: str = ""
    source_references: List[SourceReference] = Field(default_factory=list)
    graph_spec: Optional[GraphSpec] = None
    validation_status: Literal["valid", "pending", "rejected"] = "pending"
    validation_notes: List[str] = Field(default_factory=list)

    @field_validator("question_text", "correct_answer", mode="before")
    @classmethod
    def _require_non_empty(cls, v: Any) -> str:
        text = str(v or "").strip()
        if not text:
            raise ValueError("Required question field cannot be empty.")
        return text

    @field_validator("question_type", mode="before")
    @classmethod
    def _coerce_qtype(cls, v: Any) -> str:
        return _normalize_qtype(v)

    @field_validator("difficulty_level", mode="before")
    @classmethod
    def _coerce_diff(cls, v: Any) -> str:
        return _normalize_difficulty(v)

    @field_validator("estimated_completion_seconds", mode="before")
    @classmethod
    def _coerce_secs(cls, v: Any) -> int:
        try:
            secs = int(float(v))
        except (TypeError, ValueError):
            return 60
        return max(15, min(900, secs))

    @field_validator("step_by_step_solution", mode="before")
    @classmethod
    def _coerce_steps(cls, v: Any) -> List[str]:
        if isinstance(v, str) and v.strip():
            return [line.strip() for line in v.splitlines() if line.strip()]
        if isinstance(v, list):
            return [str(x).strip() for x in v if str(x or "").strip()]
        return []

    @field_validator("answer_options", "accepted_alternative_answers", mode="before")
    @classmethod
    def _coerce_str_list(cls, v: Any) -> List[str]:
        if not isinstance(v, list):
            return []
        return [str(x).strip() for x in v if str(x or "").strip()]

    @field_validator("source_references", mode="before")
    @classmethod
    def _coerce_sources(cls, v: Any) -> List[Any]:
        if not isinstance(v, list):
            return []
        out: List[Any] = []
        for item in v:
            if isinstance(item, SourceReference):
                out.append(item)
            elif isinstance(item, dict) and str(item.get("document_name", "")).strip():
                out.append(item)
        return out

    def to_student_view(self, is_diagnostic: bool) -> Dict[str, Any]:
        """Return a sanitized question dict that NEVER leaks answers during active assessment."""
        payload: Dict[str, Any] = {
            "question_id": self.question_id,
            "subject": self.subject,
            "unit_id": self.unit_id,
            "unit_name": self.unit_name,
            "topic_id": self.topic_id,
            "topic_name": self.topic_name,
            "learning_objective": self.learning_objective,
            "question_type": self.question_type,
            "question_text": self.question_text,
            "answer_options": list(self.answer_options),
            "difficulty_level": self.difficulty_level,
            "estimated_completion_seconds": self.estimated_completion_seconds,
            "graph_spec": self.graph_spec,
        }
        # Only expose optional hint in Practice Quiz mode, NEVER in Diagnostic Assessment
        if not is_diagnostic and self.hint:
            payload["hint"] = self.hint
        return payload


class QuestionBatchLLMResponse(BaseModel):
    """Validated JSON envelope returned by Groq when generating a batch of questions."""

    questions: List[QuestionModel] = Field(default_factory=list)
    insufficient_topics: List[str] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)


class AnswerEvaluationResult(BaseModel):
    """Structured output of deterministic or semantic answer evaluation."""

    is_correct: bool
    partial_credit: float = Field(default=0.0, ge=0.0, le=1.0)
    evaluation_method: str
    evaluation_confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    feedback: str = ""
    needs_review: bool = False
    detected_error_hint: str = ""


class ShortAnswerLLMReview(BaseModel):
    """Validated Groq rubric evaluation for subjective short-answer responses."""

    is_correct: bool
    partial_credit: float = Field(default=0.0, ge=0.0, le=1.0)
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)
    feedback: str = ""
    needs_review: bool = False
    mistake_category: str = "Insufficient evidence to classify"


class MistakeItem(BaseModel):
    """Structured mistake classification distinguishing observations from AI inferences."""

    question_id: str
    topic_id: str = ""
    topic_name: str = ""
    mistake_category: str = "Insufficient evidence to classify"
    evidence_basis: Literal[
        "confirmed_pattern", "single_response_limited", "ai_inferred"
    ] = "single_response_limited"
    explanation: str = ""
    relevant_concept: str = ""
    recommended_action: str = ""


class MistakeAnalysisLLMResponse(BaseModel):
    """Validated batch mistake classification response from Groq."""

    mistakes: List[MistakeItem] = Field(default_factory=list)
    pattern_summary: List[str] = Field(default_factory=list)


class TopicMasteryRecord(BaseModel):
    """Preliminary topic-level mastery estimate derived from independent diagnostic answers."""

    student_id: int
    subject: str
    unit_id: str = ""
    unit_name: str = ""
    topic_id: str
    topic_name: str
    mastery_percentage: Optional[float] = None
    mastery_category: str = "Not Assessed"
    independent_correct: int = 0
    independent_attempted: int = 0
    hinted_correct: int = 0
    retry_correct: int = 0
    total_attempted: int = 0
    weighted_score: float = 0.0
    is_preliminary: bool = True


class RecommendationItem(BaseModel):
    """Prioritized study next-step recommendation."""

    priority: int
    title: str
    reason: str
    topic_id: str = ""
    topic_name: str = ""
    is_prerequisite: bool = False
