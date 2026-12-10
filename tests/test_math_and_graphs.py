"""Unit tests for SymPy MathEvaluator, GraphService, and QuestionValidator."""

from __future__ import annotations

from models.assessment_models import (
    GraphFunctionSpec,
    GraphPointSpec,
    GraphSpec,
    NumberLineIntervalSpec,
    QuestionModel,
)
from services.graph_service import GraphService
from services.math_evaluator import MathEvaluator
from services.question_validator import QuestionValidator


def test_math_evaluator_equivalence_fractions_algebra_inequalities_units_and_safety() -> None:
    me = MathEvaluator(tolerance=1e-3)

    # Equivalent fractions, decimals, LaTeX, scientific notation, roots, algebra
    assert me.check_equivalence("0.75", "3/4").is_equivalent
    assert me.check_equivalence("\\frac{6}{8}", "0.75").is_equivalent
    assert me.check_equivalence("2x + 6", "2(x + 3)").is_equivalent
    assert me.check_equivalence("2*sqrt(2)", "sqrt(8)").is_equivalent
    assert me.check_equivalence("|x - 2| + 1", "Abs(x - 2) + 1").is_equivalent
    assert me.check_equivalence("2.5 x 10^4", "25000").is_equivalent
    assert me.check_equivalence("3.1415", "3.1416").is_equivalent  # within tolerance
    assert me.check_equivalence("(2, -3)", "(4/2, -3.0)").is_equivalent
    assert me.check_equivalence("y = 2x + 3", "2x - y + 3 = 0").is_equivalent
    assert me.check_equivalence("-4 >= x", "x <= -4").is_equivalent
    assert me.check_equivalence("12 cm", "12.0 cm").is_equivalent
    assert me.check_equivalence("50%", "0.5").is_equivalent

    # Incorrect answers & deterministic error hints
    sign_err = me.check_equivalence("4", "-4")
    assert not sign_err.is_equivalent
    assert sign_err.detected_error_hint == "sign_error"

    ineq_err = me.check_equivalence("x >= -4", "x <= -4")
    assert not ineq_err.is_equivalent
    assert ineq_err.detected_error_hint == "inequality_sign_not_reversed"

    unit_err = me.check_equivalence("12 m", "12 cm")
    assert not unit_err.is_equivalent
    assert unit_err.detected_error_hint == "unit_mismatch"

    # Security: arbitrary Python execution must be strictly rejected
    assert me.parse_safe_expression("__import__('os').system('echo hacked')") is None
    assert me.parse_safe_expression("eval('1+1')") is None
    assert me.parse_safe_expression("lambda x: x + 1") is None


def test_graph_service_renders_coordinate_inequality_and_number_line_and_blocks_answer_leak() -> None:
    gs = GraphService()

    # Inequality shaded region graph with answer accidentally in title/label -> sanitized!
    spec = GraphSpec(
        graph_type="inequality",
        title="Graph of y >= 2x - 3",
        x_range=(-6, 6),
        y_range=(-6, 6),
        functions=[
            GraphFunctionSpec(
                expression="2*x - 3",
                label="y >= 2x - 3",
                inequality=">=",
            )
        ],
        points=[GraphPointSpec(x=0, y=-3, label="(0,-3)")],
    )
    ok, notes = gs.validate_graph_spec(spec, correct_answer="y >= 2x - 3")
    assert ok is True
    assert spec.title == "Coordinate Graph"
    assert spec.functions[0].label == "f(x)"
    fig = gs.build_figure(spec)
    assert len(fig.data) >= 3  # shaded area + boundary line + point

    # Number line graph
    nl_spec = GraphSpec(
        graph_type="number_line",
        title="Solution on Number Line",
        x_range=(-8, 8),
        number_line_intervals=[NumberLineIntervalSpec(point=-2, operator=">")],
    )
    ok_nl, _ = gs.validate_graph_spec(nl_spec)
    assert ok_nl is True
    fig_nl = gs.build_figure(nl_spec)
    assert len(fig_nl.data) >= 3

    # Invalid expression rejected
    bad_spec = GraphSpec(
        graph_type="function",
        functions=[GraphFunctionSpec(expression="__import__('os')")],
    )
    ok_bad, _ = gs.validate_graph_spec(bad_spec)
    assert ok_bad is False


def test_question_validator_catches_ambiguous_mcq_missing_graph_and_fake_sources() -> None:
    validator = QuestionValidator()
    allowed_topics = {"top_1"}
    allowed_docs = [
        {"id": 1, "original_filename": "algebra.pdf", "unit_chapter": "Unit 1", "material_type": "Textbook", "page_count": 5}
    ]

    # 1. Ambiguous MCQ (0.5 and 1/2 are mathematically equivalent!) -> rejected
    ambig_q = QuestionModel(
        topic_id="top_1",
        question_type="multiple_choice",
        question_text="What is the slope of the line passing through (0,0) and (2,1)?",
        answer_options=["1/2", "0.5", "2", "-2"],
        correct_answer="1/2",
        explanation="Slope is rise over run = 1/2.",
    )
    ok, notes = validator.validate_question(ambig_q, allowed_topics, allowed_docs)
    assert ok is False
    assert any("equivalent" in n.lower() for n in notes)

    # 2. Question referencing a graph without graph_spec -> rejected
    no_graph_q = QuestionModel(
        topic_id="top_1",
        question_type="multiple_choice",
        question_text="Based on the graph below, what is the vertex of the function?",
        answer_options=["(2, 1)", "(-2, 1)", "(1, 2)", "(0, 0)"],
        correct_answer="(2, 1)",
        explanation="The vertex is at (2, 1).",
        graph_spec=None,
    )
    ok2, notes2 = validator.validate_question(no_graph_q, allowed_topics, allowed_docs)
    assert ok2 is False
    assert any("graph" in n.lower() for n in notes2)

    # 3. Valid question strips hallucinated citations while keeping real ones
    valid_q = QuestionModel(
        topic_id="top_1",
        question_type="multiple_choice",
        question_text="Solve for x: $2x + 4 = 10$.",
        answer_options=["3", "4", "7", "-3"],
        correct_answer="3",
        explanation="Subtract 4 to get 2x = 6, then divide by 2.",
        source_references=[
            {"document_id": 1, "document_name": "algebra.pdf", "page_number": 2},
            {"document_id": 999, "document_name": "fake_book.pdf", "page_number": 99},
        ],
    )
    ok3, _ = validator.validate_question(valid_q, allowed_topics, allowed_docs)
    assert ok3 is True
    assert len(valid_q.source_references) == 1
    assert valid_q.source_references[0].document_name == "algebra.pdf"
