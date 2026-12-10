"""Encouraging, visual Assessment Results Dashboard with topic/unit charts and recommendations."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import plotly.graph_objects as go
import streamlit as st

from config import (
    MASTERY_NEEDS_FOUNDATION,
    MASTERY_NEEDS_PRACTICE,
    MASTERY_NOT_ASSESSED,
    MASTERY_NOT_ENOUGH_EVIDENCE,
    MASTERY_STRONG,
)
from services.assessment_service import AssessmentService
from services.lesson_service import LessonService
from views.ui_components import escape_html, format_display_date, render_metric_card


def _format_duration(seconds: int) -> str:
    mins, secs = divmod(max(0, int(seconds)), 60)
    if mins == 0:
        return f"{secs}s"
    return f"{mins}m {secs}s"


def _build_topic_chart(topic_mastery: List[Dict[str, Any]]) -> Optional[go.Figure]:
    assessed = [
        m for m in topic_mastery if m.get("mastery_category") != MASTERY_NOT_ASSESSED
    ]
    if not assessed:
        return None

    names: List[str] = []
    values: List[float] = []
    colors: List[str] = []
    labels: List[str] = []

    color_map = {
        MASTERY_STRONG: "#10B981",
        "Developing": "#0284C7",
        MASTERY_NEEDS_PRACTICE: "#F59E0B",
        MASTERY_NEEDS_FOUNDATION: "#EF4444",
        MASTERY_NOT_ENOUGH_EVIDENCE: "#94A3B8",
    }

    for rec in assessed:
        t_name = rec["topic_name"]
        names.append(t_name if len(t_name) <= 28 else t_name[:26] + "…")
        pct = rec.get("mastery_percentage")
        cat = rec.get("mastery_category", MASTERY_NOT_ENOUGH_EVIDENCE)
        if pct is None:
            # Show raw independent proportion subtly while labeling Not Enough Evidence
            att = max(1, int(rec.get("total_attempted", 0)))
            corr = int(rec.get("independent_correct", 0))
            val = round((corr / float(att)) * 100.0, 1) if rec.get("total_attempted", 0) > 0 else 0.0
            values.append(val)
            labels.append("Not Enough Evidence")
        else:
            values.append(float(pct))
            labels.append(f"{pct:.0f}% ({cat})")
        colors.append(color_map.get(cat, "#64748B"))

    fig = go.Figure(
        go.Bar(
            x=values,
            y=names,
            orientation="h",
            marker_color=colors,
            text=labels,
            textposition="auto",
        )
    )
    fig.update_layout(
        title=dict(text="Topic-Wise Preliminary Performance", font=dict(size=14, color="#0F172A")),
        xaxis=dict(range=[0, 108], title="Score (%)", showgrid=True, gridcolor="#F1F5F9"),
        yaxis=dict(autorange="reversed"),
        height=max(240, 48 * len(names) + 90),
        margin=dict(l=20, r=20, t=45, b=35),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
    )
    return fig


def _build_unit_chart(unit_performance: List[Dict[str, Any]]) -> Optional[go.Figure]:
    if not unit_performance:
        return None
    names = [
        u["unit_name"] if len(u["unit_name"]) <= 24 else u["unit_name"][:22] + "…"
        for u in unit_performance
    ]
    vals = [float(u["accuracy_pct"]) for u in unit_performance]
    texts = [f"{u['correct']}/{u['total']} ({u['accuracy_pct']:.0f}%)" for u in unit_performance]

    fig = go.Figure(
        go.Bar(
            x=names,
            y=vals,
            marker_color="#4338CA",
            text=texts,
            textposition="auto",
        )
    )
    fig.update_layout(
        title=dict(text="Unit-Wise Performance", font=dict(size=14, color="#0F172A")),
        yaxis=dict(range=[0, 110], title="Accuracy (%)", showgrid=True, gridcolor="#F1F5F9"),
        height=300,
        margin=dict(l=25, r=20, t=45, b=45),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
    )
    return fig


def render_assessment_results(
    student: Dict[str, Any],
    assessment_service: AssessmentService,
    lesson_service: Optional[LessonService] = None,
) -> None:
    """Render the complete encouraging Assessment Results Dashboard."""
    sid = student["id"]
    aid: Optional[int] = st.session_state.get("results_assessment_id")

    if aid is None:
        completed = assessment_service.list_assessments(sid, status="completed")
        if completed:
            aid = completed[0]["id"]
            st.session_state["results_assessment_id"] = aid
        else:
            st.info("Complete a Diagnostic Assessment or Practice Quiz to view your results here.")
            st.button(
                "🚀 Start an Assessment →",
                type="primary",
                key="res_empty_start",
                on_click=lambda: st.session_state.update({"current_page": "assessment_setup"}),
            )
            return

    data = assessment_service.get_assessment_results(int(aid), sid)
    assessment = data["assessment"]
    summary = assessment.get("summary") or {}
    grouped_topics = data["grouped_topics"]
    incorrect_items = data["incorrect_items"]
    recommendations = data["recommendations"]

    score_pct = float(assessment.get("score_percentage") or 0.0)
    encouragement = (
        "Fantastic work — you're showing strong momentum!"
        if score_pct >= 80
        else (
            "Great effort! You've built a solid base and we have a clear path for what to practice next."
            if score_pct >= 60
            else "Thank you for completing this check-in! Every question helps us build a focused step-by-step study plan for you."
        )
    )

    st.markdown(
        f'<div class="em-hero">'
        f'<div class="em-hero-kicker">{escape_html(assessment["mode"])} Results • {escape_html(assessment["subject"])}</div>'
        f'<h1>Great Effort, {escape_html(student["name"])}!</h1>'
        f'<p class="em-hero-meta">{encouragement} Completed {escape_html(format_display_date(assessment["completed_at"]))}.</p>'
        f'</div>',
        unsafe_allow_html=True,
    )

    # 8 Summary Metrics (2 crisp rows of 4)
    r1 = st.columns(4)
    with r1[0]:
        render_metric_card("Overall Score", f"{score_pct:.0f}%", "Preliminary estimate", accent="emerald")
    with r1[1]:
        render_metric_card(
            "Correct",
            str(assessment["correct_count"]),
            f"of {summary.get('total_questions', len(assessment['question_ids']))} questions",
            accent="teal",
        )
    with r1[2]:
        render_metric_card(
            "To Review",
            str(assessment["incorrect_count"]),
            f"{assessment['skipped_count']} skipped",
            accent="amber",
        )
    with r1[3]:
        render_metric_card(
            "Time Spent",
            _format_duration(assessment["elapsed_seconds"]),
            f"{summary.get('topics_assessed', 0)} topic(s) assessed",
            accent="sky",
        )

    st.caption(
        "ℹ️ Mastery categories are **preliminary learning estimates** based on independent responses "
        "(at least 3 independent questions per topic are required before assigning a mastery band)."
    )

    # Topic-wise & Unit-wise Charts
    c_left, c_right = st.columns(2)
    topic_fig = _build_topic_chart(summary.get("topic_mastery", []))
    unit_fig = _build_unit_chart(summary.get("unit_performance", []))

    with c_left:
        if topic_fig is not None:
            st.plotly_chart(topic_fig, use_container_width=True, config={"displayModeBar": False})
    with c_right:
        if unit_fig is not None:
            st.plotly_chart(unit_fig, use_container_width=True, config={"displayModeBar": False})

    # Topic Mastery Groups
    st.markdown("#### 🎯 Topic Mastery Overview")
    group_specs = [
        (MASTERY_STRONG, "🌟 Strong Understanding", "em-badge-processed"),
        ("Needs Revision", "📈 Needs Revision (Developing)", "em-badge-pending"),
        (MASTERY_NEEDS_PRACTICE, "🔨 Needs Practice", "em-badge-ocr"),
        (MASTERY_NEEDS_FOUNDATION, "🌱 Needs Foundation", "em-badge-failed"),
        (MASTERY_NOT_ENOUGH_EVIDENCE, "⏳ Not Enough Evidence", "em-badge-neutral"),
        (MASTERY_NOT_ASSESSED, "📋 Not Assessed", "em-badge-neutral"),
    ]

    g_cols = st.columns(2)
    col_idx = 0
    for key, title, badge_cls in group_specs:
        items = grouped_topics.get(key) or []
        if not items:
            continue
        with g_cols[col_idx % 2]:
            with st.container(border=True):
                st.markdown(f"**{title}** ({len(items)})")
                for rec in items:
                    pct_txt = (
                        f" — {rec['mastery_percentage']:.0f}%"
                        if rec.get("mastery_percentage") is not None
                        else ""
                    )
                    detail_txt = (
                        f" ({rec['independent_correct']}/{rec['independent_attempted']} independent)"
                        if rec.get("independent_attempted", 0) > 0
                        else ""
                    )
                    st.markdown(
                        f'- **{escape_html(rec["topic_name"])}** '
                        f'<span class="em-badge {badge_cls}">{escape_html(key)}{pct_txt}</span>'
                        f'<span style="font-size:0.8rem;color:#64748B;">{escape_html(detail_txt)}</span>',
                        unsafe_allow_html=True,
                    )
        col_idx += 1

    # Learning Gaps / Observed Patterns
    patterns = summary.get("pattern_summary") or []
    if patterns:
        st.markdown("#### 🔍 Key Observations & Learning Gaps")
        with st.container(border=True):
            for note in patterns:
                st.markdown(f"- {note}")

    # Prioritized Learning Recommendations
    st.markdown("#### 🗺️ Recommended Next Steps")
    if recommendations:
        with st.container(border=True):
            for rec in recommendations:
                prereq_pill = (
                    ' <span class="em-badge em-badge-ocr">Prerequisite First</span>'
                    if rec.get("is_prerequisite")
                    else ""
                )
                st.markdown(
                    f"**{rec['priority']}. {escape_html(rec['title'])}**{prereq_pill}",
                    unsafe_allow_html=True,
                )
                st.caption(rec.get("reason", ""))
    else:
        st.info("You're on track! Try another practice session or explore the next unit.")

    # Guided Bottom Navigation Bar
    st.divider()
    b1, b2, b3 = st.columns([1.1, 1.1, 1.4])
    with b1:
        st.button(
            f"🔍 Review My Mistakes ({len(incorrect_items)})",
            type="primary" if incorrect_items else "secondary",
            disabled=(len(incorrect_items) == 0),
            use_container_width=True,
            key="res_go_mistakes",
            on_click=lambda a=assessment["id"]: st.session_state.update(
                {
                    "review_assessment_id": a,
                    "review_mistake_index": 0,
                    "current_page": "mistake_review",
                }
            ),
        )
    with b2:
        st.button(
            "🔄 Retake with New Questions",
            use_container_width=True,
            key="res_retake",
            on_click=lambda s=assessment["subject"], m=assessment["mode"]: st.session_state.update(
                {
                    "assessment_preselect_subject": s,
                    "assessment_preselect_mode": m,
                    "current_page": "assessment_setup",
                }
            ),
        )
    with b3:
        rec_next = (
            lesson_service.get_recommended_next_topic(sid, subject=assessment["subject"])
            if lesson_service is not None
            else None
        )
        if rec_next is not None:
            st.button(
                f"🎓 Start Personalized Learning: {rec_next.topic_name[:18]} →",
                type="primary",
                use_container_width=True,
                key="res_personalized_start",
                on_click=lambda s=rec_next.subject, t=rec_next.topic_id: st.session_state.update(
                    {
                        "active_tutor_session_id": None,
                        "tutor_launch_subject": s,
                        "tutor_launch_topic_id": t,
                        "current_page": "tutor_workspace",
                    }
                ),
            )
        else:
            st.button(
                "🎓 Start Personalized Learning →",
                type="primary",
                use_container_width=True,
                key="res_personalized_start",
                on_click=lambda: st.session_state.update(
                    {"active_tutor_session_id": None, "current_page": "tutor_workspace"}
                ),
            )
