"""Encouraging Lesson Completion Summary view with honest practice evidence and next actions."""

from __future__ import annotations

from typing import Any, Dict, Optional

import streamlit as st

from services.tutor_orchestrator import TutorOrchestrator
from views.ui_components import escape_html, render_metric_card


def _format_minutes(seconds: int) -> str:
    mins, secs = divmod(max(0, int(seconds)), 60)
    if mins == 0:
        return f"{secs}s"
    return f"{mins}m {secs}s"


def render_lesson_summary(
    student: Dict[str, Any],
    orchestrator: TutorOrchestrator,
) -> None:
    """Render the end-of-lesson summary, practice evidence breakdown, and guided next actions."""
    sid = int(student["id"])
    sess_id: Optional[int] = st.session_state.get("summary_tutor_session_id") or st.session_state.get("active_tutor_session_id")

    if sess_id is None:
        completed = orchestrator.memory.list_sessions(sid, status="completed", limit=1)
        if completed:
            sess_id = completed[0]["id"]
            st.session_state["summary_tutor_session_id"] = sess_id
        else:
            st.info("Complete a guided learning session to view your lesson summary here.")
            st.button(
                "🎓 Start Learning →",
                type="primary",
                key="lsum_empty_go",
                on_click=lambda: st.session_state.update({"current_page": "tutor_workspace"}),
            )
            return

    summary = orchestrator.get_lesson_summary(student, int(sess_id))

    st.markdown(
        f'<div class="em-hero">'
        f'<div class="em-hero-kicker">Lesson Complete • {escape_html(summary.subject)}</div>'
        f'<h1>🎉 Great Session on {escape_html(summary.topic_name)}!</h1>'
        f'<p class="em-hero-meta">{escape_html(summary.evidence_note)}</p>'
        f'</div>',
        unsafe_allow_html=True,
    )

    # 4 Evidence Metric Cards
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        render_metric_card(
            "Questions Attempted",
            str(summary.questions_attempted),
            "During this lesson",
            accent="",
        )
    with m2:
        render_metric_card(
            "Independent Correct",
            str(summary.independently_correct),
            "Solved without hints",
            accent="emerald",
        )
    with m3:
        render_metric_card(
            "Solved with Hints",
            str(summary.hinted_correct),
            f"{summary.solution_viewed_count} solution viewed",
            accent="amber",
        )
    with m4:
        render_metric_card(
            "Time Learning",
            _format_minutes(summary.time_spent_seconds),
            summary.unit_name or summary.subject,
            accent="sky",
        )

    st.markdown("")
    col_l, col_r = st.columns(2)
    with col_l:
        with st.container(border=True):
            st.markdown("##### ✅ Concepts Covered")
            for c in summary.concepts_learned:
                st.markdown(f"- {c}")
            if summary.strategies_used:
                st.caption("Teaching approaches used: " + ", ".join(summary.strategies_used))

    with col_r:
        with st.container(border=True):
            st.markdown("##### 🎯 Suggested Follow-Up Focus")
            if summary.concepts_needing_practice:
                for item in summary.concepts_needing_practice:
                    st.markdown(f"- {item}")
            else:
                st.markdown("- Keep reinforcing this topic with a short mixed practice quiz.")

            if summary.recommended_next_topic is not None:
                nxt = summary.recommended_next_topic
                st.divider()
                st.markdown(
                    f"**Next Recommended Topic:** {nxt.topic_name} "
                    f"*(_{nxt.subject}_ • {nxt.priority_tag})*"
                )
                st.caption(nxt.reason)

    st.divider()
    a1, a2, a3, a4, a5 = st.columns([1.3, 1.1, 1.0, 1.0, 1.0])
    with a1:
        nxt = summary.recommended_next_topic
        if nxt is not None:
            st.button(
                f"🚀 Continue Learning: {nxt.topic_name[:18]}",
                type="primary",
                use_container_width=True,
                key="lsum_continue_next",
                on_click=lambda s=nxt.subject, t=nxt.topic_id: st.session_state.update(
                    {
                        "tutor_launch_subject": s,
                        "tutor_launch_topic_id": t,
                        "active_tutor_session_id": None,
                        "current_page": "tutor_workspace",
                    }
                ),
            )
        else:
            st.button(
                "🎓 Continue Learning",
                type="primary",
                use_container_width=True,
                key="lsum_continue_pick",
                on_click=lambda: st.session_state.update(
                    {"active_tutor_session_id": None, "current_page": "tutor_workspace"}
                ),
            )
    with a2:
        st.button(
            "⚡ Practice This Topic",
            use_container_width=True,
            key="lsum_practice_topic",
            on_click=lambda s=summary.subject: st.session_state.update(
                {
                    "assessment_preselect_subject": s,
                    "assessment_preselect_mode": "Practice Quiz",
                    "current_page": "assessment_setup",
                }
            ),
        )
    with a3:
        st.button(
            "📖 Review Lesson",
            use_container_width=True,
            key="lsum_review",
            on_click=lambda sid_val=summary.session_id: st.session_state.update(
                {
                    "active_tutor_session_id": sid_val,
                    "current_page": "tutor_workspace",
                }
            ),
        )
    with a4:
        if st.button("☕ Take a Break", use_container_width=True, key="lsum_break"):
            orchestrator.memory.start_break(
                summary.session_id,
                sid,
                break_duration_minutes=int(student.get("preferred_break_duration", 10)),
            )
            st.session_state["active_tutor_session_id"] = summary.session_id
            st.session_state["current_page"] = "tutor_workspace"
            st.rerun()
    with a5:
        st.button(
            "🏠 Dashboard",
            use_container_width=True,
            key="lsum_dash",
            on_click=lambda: st.session_state.update({"current_page": "dashboard"}),
        )
