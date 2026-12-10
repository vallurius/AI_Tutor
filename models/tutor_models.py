"""Pydantic structured schemas for Phase 4 Interactive AI Tutor & Visual Explanations."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, field_validator

from config import TEACHING_STRATEGIES, TUTOR_RESPONSE_TYPES, VISUALIZATION_TYPES
from models.assessment_models import (
    GraphFunctionSpec,
    GraphPointSpec,
    NumberLineIntervalSpec,
)


class FractionVisualSpec(BaseModel):
    """Represents one fraction bar / pie visual segment."""

    numerator: int = Field(default=1, ge=0, le=24)
    denominator: int = Field(default=2, ge=1, le=24)
    label: str = ""


class PolygonSpec(BaseModel):
    """Represents a 2D geometric shape on a coordinate plane."""

    name: str = "Shape A"
    vertices: List[List[float]] = Field(default_factory=list)
    color: str = "#4338CA"
    dashed: bool = False


class TransformationSpec(BaseModel):
    """Specification for 2D geometric transformations (translation, reflection, rotation, dilation)."""

    transform_type: str = "translation"  # translation | reflection | rotation | dilation
    original_vertices: List[List[float]] = Field(
        default_factory=lambda: [[1.0, 1.0], [4.0, 1.0], [2.0, 3.0]]
    )
    dx: float = 0.0
    dy: float = 0.0
    axis: str = "y"  # x | y | y=x | origin
    angle_deg: float = 90.0  # 90 | 180 | 270 | -90
    scale_factor: float = 2.0
    original_label: str = "Original Shape"
    transformed_label: str = "Transformed Shape"

    @field_validator("transform_type", mode="before")
    @classmethod
    def _norm_transform(cls, v: Any) -> str:
        raw = str(v or "translation").strip().lower()
        if raw in ("translation", "reflection", "rotation", "dilation"):
            return raw
        if "reflect" in raw:
            return "reflection"
        if "rotat" in raw:
            return "rotation"
        if "dilat" in raw or "scale" in raw:
            return "dilation"
        return "translation"


class AngleSpec(BaseModel):
    """Specification for angle geometry diagram."""

    degrees: float = Field(default=60.0, ge=0.0, le=360.0)
    label: str = "Angle"
    show_supplementary: bool = False


class BarGraphSpec(BaseModel):
    """Specification for categorical bar chart visualization."""

    categories: List[str] = Field(default_factory=list)
    values: List[float] = Field(default_factory=list)
    x_label: str = "Category"
    y_label: str = "Value"
    color: str = "#4338CA"


class ScatterPlotSpec(BaseModel):
    """Specification for scatter plot (with optional linear trendline)."""

    x_values: List[float] = Field(default_factory=list)
    y_values: List[float] = Field(default_factory=list)
    x_label: str = "x"
    y_label: str = "y"
    show_trendline: bool = False


class VisualizationSpec(BaseModel):
    """Validated programmatic visualization spec (never executes arbitrary LLM code)."""

    viz_type: str = "linear"
    title: str = "Visual Exploration"
    caption: str = ""
    x_range: List[float] = Field(default_factory=lambda: [-8.0, 8.0])
    y_range: List[float] = Field(default_factory=lambda: [-8.0, 8.0])
    x_label: str = "x"
    y_label: str = "y"
    functions: List[GraphFunctionSpec] = Field(default_factory=list)
    points: List[GraphPointSpec] = Field(default_factory=list)
    number_line_intervals: List[NumberLineIntervalSpec] = Field(default_factory=list)
    fractions: List[FractionVisualSpec] = Field(default_factory=list)
    shapes: List[PolygonSpec] = Field(default_factory=list)
    transformation: Optional[TransformationSpec] = None
    angle: Optional[AngleSpec] = None
    bar_data: Optional[BarGraphSpec] = None
    scatter_data: Optional[ScatterPlotSpec] = None
    interactive_preset: Optional[str] = None
    interactive_params: Dict[str, float] = Field(default_factory=dict)
    reveal_answer_safe: bool = True

    @field_validator("viz_type", mode="before")
    @classmethod
    def _norm_viz_type(cls, v: Any) -> str:
        raw = str(v or "linear").strip().lower().replace(" ", "_").replace("-", "_")
        if raw in VISUALIZATION_TYPES:
            return raw
        if "quad" in raw or "parabola" in raw:
            return "quadratic"
        if "abs" in raw:
            return "absolute_value"
        if "ineq" in raw:
            return "inequality"
        if "number" in raw:
            return "number_line"
        if "frac" in raw:
            return "fractions"
        if "transform" in raw or "reflect" in raw or "rotat" in raw or "translat" in raw or "dilat" in raw:
            return "transformation"
        if "angle" in raw:
            return "angles"
        if "bar" in raw:
            return "bar_graph"
        if "scatter" in raw:
            return "scatter_plot"
        if "geo" in raw or "shape" in raw or "triang" in raw or "poly" in raw:
            return "geometry"
        if "point" in raw or "coord" in raw:
            return "coordinate_points"
        return "function"

    @field_validator("x_range", "y_range", mode="before")
    @classmethod
    def _norm_range(cls, v: Any) -> List[float]:
        if isinstance(v, (list, tuple)) and len(v) == 2:
            lo, hi = float(v[0]), float(v[1])
            if lo < hi:
                return [lo, hi]
        return [-8.0, 8.0]


class TutorSourceReference(BaseModel):
    """Source citation distinguishing uploaded study materials from general examples."""

    document_id: Optional[int] = None
    document_name: str = ""
    unit_chapter: str = ""
    page_number: Optional[int] = None
    origin: str = "uploaded_material"  # uploaded_material | general_educational_example

    @field_validator("origin", mode="before")
    @classmethod
    def _norm_origin(cls, v: Any) -> str:
        raw = str(v or "uploaded_material").strip().lower()
        if "general" in raw or "supplement" in raw or "external" in raw:
            return "general_educational_example"
        return "uploaded_material"


class WorkedExampleModel(BaseModel):
    """Structured step-by-step worked example for teaching."""

    title: str = "Worked Example"
    problem: str = ""
    steps: List[str] = Field(default_factory=list)
    final_answer: str = ""
    takeaway: str = ""


class TutorPracticeQuestionSpec(BaseModel):
    """Comprehension check or guided practice question embedded in a tutoring lesson."""

    question_text: str = ""
    question_type: str = "multiple_choice"
    answer_options: List[str] = Field(default_factory=list)
    correct_answer: str = ""
    accepted_alternative_answers: List[str] = Field(default_factory=list)
    hint: str = ""
    explanation: str = ""
    step_by_step_solution: List[str] = Field(default_factory=list)
    is_independent_practice: bool = False

    @field_validator("question_type", mode="before")
    @classmethod
    def _norm_qtype(cls, v: Any) -> str:
        raw = str(v or "multiple_choice").strip().lower().replace(" ", "_").replace("-", "_")
        allowed = {
            "multiple_choice",
            "true_false",
            "fill_in_the_blank",
            "numerical",
            "short_answer",
            "mathematical_expression",
            "graph_based",
        }
        return raw if raw in allowed else "short_answer"


class TutorResponseModel(BaseModel):
    """Strict Pydantic contract for every structured AI Tutor response."""

    response_type: str = "concept_explanation"
    topic_id: str = ""
    learning_objective: str = ""
    teaching_strategy: str = "Step-by-step explanation"
    title: str = ""
    explanation: str = ""
    why_it_matters: str = ""
    prerequisite_review: str = ""
    worked_examples: List[WorkedExampleModel] = Field(default_factory=list)
    mathematical_expressions: List[str] = Field(default_factory=list)
    visualization: Optional[VisualizationSpec] = None
    practice_question: Optional[TutorPracticeQuestionSpec] = None
    hint: str = ""
    socratic_prompt: str = ""
    full_solution: str = ""
    suggested_next_action: str = "I Understand"
    source_references: List[TutorSourceReference] = Field(default_factory=list)
    grounded_in_materials: bool = True
    supplemental_knowledge_note: str = ""
    is_off_topic: bool = False

    @field_validator("response_type", mode="before")
    @classmethod
    def _norm_resp_type(cls, v: Any) -> str:
        raw = str(v or "concept_explanation").strip().lower().replace(" ", "_").replace("-", "_")
        return raw if raw in TUTOR_RESPONSE_TYPES else "concept_explanation"

    @field_validator("teaching_strategy", mode="before")
    @classmethod
    def _norm_strategy(cls, v: Any) -> str:
        raw = str(v or "").strip()
        for s in TEACHING_STRATEGIES:
            if s.lower() == raw.lower():
                return s
        return raw or "Step-by-step explanation"


class LessonRecommendation(BaseModel):
    """Recommended next topic to study based on diagnostics, prerequisites, and curriculum."""

    subject: str
    unit_id: str = ""
    unit_name: str = ""
    topic_id: str
    topic_name: str
    reason: str = ""
    priority_tag: str = "Recommended"
    has_active_session: bool = False
    active_session_id: Optional[int] = None


class LessonSummaryModel(BaseModel):
    """End-of-lesson completion summary with honest practice evidence (never over-claiming mastery)."""

    session_id: int
    subject: str
    unit_name: str
    topic_id: str
    topic_name: str
    concepts_learned: List[str] = Field(default_factory=list)
    questions_attempted: int = 0
    independently_correct: int = 0
    hinted_correct: int = 0
    solution_viewed_count: int = 0
    incorrect_count: int = 0
    concepts_needing_practice: List[str] = Field(default_factory=list)
    time_spent_seconds: int = 0
    strategies_used: List[str] = Field(default_factory=list)
    evidence_note: str = ""
    recommended_next_topic: Optional[LessonRecommendation] = None
