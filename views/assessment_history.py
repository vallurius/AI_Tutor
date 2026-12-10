"""Assessment History, Resume Incomplete Sessions, Comparison Charts, and Topic Mastery view."""

from __future__ import annotations

from typing import Any, Dict, List

import plotly.graph_objects as go
import streamlit as st

from config import (
    ASSESSMENT_STATUS_COMPLETED,
    ASSESSMENT_STATUS_IN_PROGRESS,
    ASSESSMENT_STATUS_PAUSED,
)
from services.assessment_service import AssessmentService
from views.ui_components import escape_html, format_display_date


def _format_duration(seconds: int) -> str:
    mins, secs = divmod(max(0, int(seconds)), 60)
    return f"{mins}m {secs}s" if mins else f"{secs}s"


def render_assessment_history(
    student: Dict[str, Any],
    assessment_service: AssessmentService,
) -> None:
    """Display student's assessment history, resume options, score comparisons, and mastery table."""
    sid = student["id"]
    all_assessments = assessment_service.list_assessments(sid)
    mastery_rows = assessment_service.db.list_topic_mastery(sid)

    st.markdown(
        f'<div class="em-hero">'
        f'<div class="em-hero-kicker">My Progress & Assessment History • {escape_html(student["name"])}</div>'
        f'<h1>Track Your Learning Growth</h1>'
        f'<p class="em-hero-meta">'
        f'Resume paused assessments, compare results over time, review past mistakes, or retake with fresh questions.'
        f'</p>'
        f'</div>',
        unsafe_allow_html=True,
    )

    if not all_assessments:
        st.info("You haven't started an assessment yet. Start a Diagnostic Assessment to see your progress here!")
        st.button(
            "🚀 Start Your First Assessment →",
            type="primary",
            key="hist_empty_start",
            on_click=lambda: st.session_state.update({"current_page": "assessment_setup"}),
        )
        return

    # 1. Incomplete / Paused Assessments
    incomplete = [
        a
        for a in all_assessments
        if a["status"] in (ASSESSMENT_STATUS_IN_PROGRESS, ASSESSMENT_STATUS_PAUSED)
    ]
    if incomplete:
        st.markdown("#### ⏯️ In-Progress & Paused Assessments")
        for a in incomplete:
            total_q = len(a["question_ids"])
            done_q = min(int(a["current_question_index"]), total_q)
            with st.container(border=True):
                c1, c2 = st.columns([3.8, 1.2], vertical_alignment="center")
                with c1:
                    st.markdown(
                        f"**{a['subject']} — {a['mode']}** (`{a['status'].replace('_', ' ').title()}`)"
                    )
                    st.caption(
                        f"Question {done_q}/{total_q} • Elapsed {_format_duration(a['elapsed_seconds'])} "
                        f"• Started {format_display_date(a['started_at'])}"
                    )
                with c2:
                    if st.button(
                        "Resume →",
                        type="primary",
                        key=f"hist_resume_{a['id']}",
                        use_container_width=True,
                    ):
                        assessment_service.resume_assessment(a["id"], sid)
                        st.session_state["active_assessment_id"] = a["id"]
                        st.session_state["current_page"] = "assessment_session"
                        st.rerun()

    # 2. Completed Assessments & Comparison Chart
    completed = [a for a in all_assessments if a["status"] == ASSESSMENT_STATUS_COMPLETED]
    if completed:
        subjects_done = sorted({a["subject"] for a in completed})
        subj_filter = st.selectbox(
            "Filter History by Subject",
            options=["All"] + subjects_done,
            key=f"hist_subj_filter_{sid}",
        )
        filtered = (
            completed
            if subj_filter == "All"
            else [a for a in completed if a["subject"] == subj_filter]
        )

        # Score comparison chart when 2+ completed assessments exist
        if len(filtered) >= 2:
            ordered = list(reversed(filtered))
            fig = go.Figure(
                go.Scatter(
                    x=[f"#{i + 1} ({format_display_date(a['completed_at'])})" for i, a in enumerate(ordered)],
                    y=[float(a["score_percentage"] or 0.0) for a in ordered],
                    mode="lines+markers+text",
                    text=[f"{float(a['score_percentage'] or 0.0):.0f}%" for a in ordered],
                    textposition="top center",
                    line=dict(color="#4338CA", width=3),
                    marker=dict(size=10, color="#0D9488"),
                )
            )
            fig.update_layout(
                title=dict(text="Score Comparison Across Assessments", font=dict(size=14, color="#0F172A")),
                yaxis=dict(range=[0, 110], title="Score (%)", showgrid=True, gridcolor="#F1F5F9"),
                height=260,
                margin=dict(l=30, r=20, t=45, b=35),
                plot_bgcolor="#FFFFFF",
                paper_bgcolor="#FFFFFF",
            )
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

        st.markdown("#### ✅ Completed Assessments")
        for a in filtered:
            pct = float(a["score_percentage"] or 0.0)
            total_q = len(a["question_ids"])
            with st.container(border=True):
                c1, c2, c3, c4 = st.columns([3.0, 1.1, 1.1, 1.1], vertical_alignment="center")
                with c1:
                    st.markdown(f"**{a['subject']} — {a['mode']}**")
                    st.caption(
                        f"Score: **{pct:.0f}%** ({a['correct_count']}/{total_q} correct • "
                        f"{a['incorrect_count']} to review) • "
                        f"{_format_duration(a['elapsed_seconds'])} • "
                        f"{format_display_date(a['completed_at'])}"
                    )
                with c2:
                    st.button(
                        "View Results",
                        type="secondary",
                        key=f"hist_res_{a['id']}",
                        on_click=lambda aid=a["id"]: st.session_state.update(
                            {"results_assessment_id": aid, "current_page": "assessment_results"}
                        ),
                    )
                with c3:
                    st.button(
                        "Review Mistakes",
                        type="secondary",
                        disabled=(a["incorrect_count"] == 0),
                        key=f"hist_mis_{a['id']}",
                        on_click=lambda aid=a["id"]: st.session_state.update(
                            {
                                "review_assessment_id": aid,
                                "review_mistake_index": 0,
                                "current_page": "mistake_review",
                            }
                        ),
                    )
                with c4:
                    st.button(
                        "Retake",
                        type="secondary",
                        key=f"hist_retake_{a['id']}",
                        on_click=lambda s=a["subject"], m=a["mode"]: st.session_state.update(
                            {
                                "assessment_preselect_subject": s,
                                "assessment_preselect_mode": m,
                                "current_page": "assessment_setup",
                            }
                        ),
                    )

    # 3. Stored Topic Mastery Summary
    if mastery_rows:
        st.divider()
        st.markdown("#### 📊 Preliminary Topic Mastery Estimates")
        st.caption("Updated after completed Diagnostic Assessments (minimum 3 independent questions per topic).")
        for row in mastery_rows:
            pct_str = (
                f"{row['mastery_percentage']:.0f}%"
                if row.get("mastery_percentage") is not None
                else "—"
            )
            with st.container(border=True):
                m1, m2 = st.columns([3.5, 1.5], vertical_alignment="center")
                with m1:
                    st.markdown(f"**{row['subject']} • {row['topic_name']}**")
                    st.caption(
                        f"Independent: {row['independent_correct']}/{row['independent_attempted']} "
                        f"• Hinted: {row['hinted_correct']} • Retries: {row['retry_correct']}"
                    )
                with m2:
                    st.markdown(f"**{row['mastery_category']}** ({pct_str})")
