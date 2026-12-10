"""Distraction-free single-question Interactive Assessment & Practice Quiz Session view."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

import streamlit as st

from config import (
    ASSESSMENT_STATUS_COMPLETED,
    ASSESSMENT_STATUS_PAUSED,
    QUESTION_TYPE_LABELS,
)
from services.assessment_service import AssessmentService, DuplicateSubmissionError
from services.graph_service import GraphService
from services.llm_service import LLMServiceError
from services.student_service import ServiceError
from views.ui_components import escape_html, render_difficulty_badge


def _format_timer(seconds: int) -> str:
    mins, secs = divmod(max(0, int(seconds)), 60)
    return f"{mins:02d}:{secs:02d}"


def render_assessment_session(
    student: Dict[str, Any],
    assessment_service: AssessmentService,
    graph_service: GraphService,
) -> None:
    """Render one question at a time with progress tracking, pause/resume, and mode-specific UX."""
    sid = student["id"]
    assessment_id: Optional[int] = st.session_state.get("active_assessment_id")

    if assessment_id is None:
        st.info("No active assessment selected.")
        st.button(
            "Start or Resume an Assessment →",
            type="primary",
            key="sess_none_setup",
            on_click=lambda: st.session_state.update({"current_page": "assessment_setup"}),
        )
        return

    assessment = assessment_service.get_assessment(int(assessment_id), sid)
    if assessment is None:
        st.warning("This assessment could not be found for the selected student.")
        st.session_state.pop("active_assessment_id", None)
        return

    if assessment["status"] == ASSESSMENT_STATUS_COMPLETED:
        st.session_state["results_assessment_id"] = assessment["id"]
        st.session_state["current_page"] = "assessment_results"
        st.rerun()

    launch_warn = st.session_state.pop("assessment_launch_warning", None)
    if launch_warn:
        st.warning(f"ℹ️ {launch_warn}")

    # Track active session wall-clock elapsed time cleanly
    timer_start_key = f"sess_start_ts_{assessment['id']}"
    if timer_start_key not in st.session_state:
        st.session_state[timer_start_key] = time.time() - int(assessment["elapsed_seconds"])

    elapsed_now = int(max(0.0, time.time() - float(st.session_state[timer_start_key])))

    # Study break screen (Practice Quiz mode honoring student's preferred break duration)
    break_key = f"sess_on_break_{assessment['id']}"
    if st.session_state.get(break_key, False):
        break_mins = int(student.get("preferred_break_duration", 10))
        with st.container(border=True):
            st.markdown(f"### ☕ Taking a {break_mins}-Minute Study Break")
            st.markdown(
                "Stretch, drink some water, and rest your eyes! Your progress is safely saved."
            )
            if st.button(
                "Resume Practice Quiz →",
                type="primary",
                key=f"sess_end_break_{assessment['id']}",
            ):
                st.session_state[break_key] = False
                st.session_state[timer_start_key] = time.time() - int(
                    assessment["elapsed_seconds"]
                )
                st.rerun()
        return

    # Paused state banner
    if assessment["status"] == ASSESSMENT_STATUS_PAUSED:
        with st.container(border=True):
            st.markdown(f"### ⏸️ {assessment['subject']} {assessment['mode']} Paused")
            st.markdown("Your progress is safely saved. Ready to pick up right where you left off?")
            if st.button("▶ Resume Assessment", type="primary", key="sess_resume_paused"):
                assessment_service.resume_assessment(assessment["id"], sid)
                st.session_state[timer_start_key] = time.time() - int(
                    assessment["elapsed_seconds"]
                )
                st.rerun()
        return

    q_ids: List[str] = assessment["question_ids"]
    total_q = len(q_ids)
    cur_idx = int(assessment["current_question_index"])
    is_diagnostic = assessment["mode"] == "Diagnostic Assessment"

    # Auto-complete if student has progressed past the final question
    if cur_idx >= total_q:
        with st.spinner("Scoring your assessment and preparing personalized insights..."):
            assessment_service.complete_assessment(
                assessment_id=assessment["id"],
                student_id=sid,
                elapsed_seconds=elapsed_now,
            )
        st.session_state["results_assessment_id"] = assessment["id"]
        st.session_state["current_page"] = "assessment_results"
        st.rerun()

    # Check optional time limit
    time_limit_min = assessment.get("time_limit_minutes")
    time_display = f"⏱️ {_format_timer(elapsed_now)}"
    if time_limit_min is not None:
        remaining = max(0, int(time_limit_min) * 60 - elapsed_now)
        time_display = f"⏱️ {_format_timer(remaining)} left"
        if remaining == 0:
            st.warning("⏰ Time limit reached! Finishing and saving your assessment.")
            assessment_service.complete_assessment(
                assessment_id=assessment["id"],
                student_id=sid,
                elapsed_seconds=elapsed_now,
            )
            st.session_state["results_assessment_id"] = assessment["id"]
            st.session_state["current_page"] = "assessment_results"
            st.rerun()

    # Compact Header Strip (distraction-free)
    h1, h2, h3 = st.columns([2.8, 1.1, 1.3], vertical_alignment="center")
    with h1:
        st.markdown(
            f"**{assessment['subject']}** • {assessment['mode']} &nbsp; "
            f"— &nbsp; **Question {cur_idx + 1} of {total_q}**"
        )
    with h2:
        st.markdown(f"<div style='text-align:right;font-weight:600;color:#475569;'>{time_display}</div>", unsafe_allow_html=True)
    with h3:
        b_col1, b_col2 = st.columns(2)
        with b_col1:
            if st.button("⏸️ Pause", key="sess_pause_btn", use_container_width=True):
                assessment_service.pause_assessment(
                    assessment["id"], sid, elapsed_seconds=elapsed_now
                )
                st.toast("Assessment paused and saved.", icon="⏸️")
                st.session_state["current_page"] = "assessment_history"
                st.rerun()
        with b_col2:
            if not is_diagnostic:
                if st.button("☕ Break", key="sess_break_btn", use_container_width=True):
                    assessment_service.pause_assessment(
                        assessment["id"], sid, elapsed_seconds=elapsed_now
                    )
                    assessment_service.resume_assessment(assessment["id"], sid)
                    st.session_state[break_key] = True
                    st.rerun()
            else:
                if st.button("Finish", key="sess_early_finish", use_container_width=True):
                    assessment_service.complete_assessment(
                        assessment["id"], sid, elapsed_seconds=elapsed_now
                    )
                    st.session_state["results_assessment_id"] = assessment["id"]
                    st.session_state["current_page"] = "assessment_results"
                    st.rerun()

    st.progress((cur_idx) / float(max(1, total_q)))

    # Fetch sanitized active question (NEVER leaks answers in Diagnostic mode!)
    q_view = assessment_service.get_active_question_for_student(assessment["id"], sid)
    if q_view is None:
        st.error("Unable to load the current question.")
        return

    qid = q_view["question_id"]
    q_start_key = f"sess_q_start_{assessment['id']}_{qid}"
    if q_start_key not in st.session_state:
        st.session_state[q_start_key] = time.time()

    # Track per-question Practice feedback & hint state
    practice_fb_key = f"sess_practice_fb_{assessment['id']}_{qid}"
    hint_used_key = f"sess_hint_used_{assessment['id']}_{qid}"

    # Main Single-Question Card
    with st.container(border=True):
        meta_l, meta_r = st.columns([3, 1.3], vertical_alignment="center")
        with meta_l:
            st.caption(
                f"{q_view['unit_name']} • {q_view['topic_name']} • "
                f"{QUESTION_TYPE_LABELS.get(q_view['question_type'], q_view['question_type'])}"
            )
        with meta_r:
            if not is_diagnostic:
                st.markdown(
                    f"<div style='text-align:right;'>{render_difficulty_badge(q_view['difficulty_level'])}</div>",
                    unsafe_allow_html=True,
                )

        # Render Question Text (supports LaTeX $...$ and $$...$$ natively!)
        st.markdown(f"#### {q_view['question_text']}")

        # Render Programmatic Plotly Graph when question includes a GraphSpec
        if q_view.get("graph_spec") is not None:
            fig = graph_service.build_figure(q_view["graph_spec"])
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

        # Practice Quiz Optional Hint (NEVER shown in Diagnostic Assessment!)
        if not is_diagnostic and q_view.get("hint"):
            if st.session_state.get(hint_used_key, False):
                st.info(f"💡 **Hint:** {q_view['hint']}")
            else:
                if st.button("💡 Show Hint", key=f"btn_hint_{assessment['id']}_{qid}"):
                    st.session_state[hint_used_key] = True
                    st.rerun()

        # Answer Input Widget
        qtype = q_view["question_type"]
        options: List[str] = q_view.get("answer_options") or []
        input_key = f"sess_ans_{assessment['id']}_{qid}"

        practice_fb: Optional[Dict[str, Any]] = st.session_state.get(practice_fb_key)
        input_disabled = bool(practice_fb and practice_fb.get("is_correct"))

        if qtype in ("multiple_choice", "true_false") or (qtype == "graph_based" and options):
            student_answer = st.radio(
                "Choose your answer:",
                options=options,
                index=None,
                key=input_key,
                disabled=input_disabled,
            )
        elif qtype == "short_answer":
            student_answer = st.text_area(
                "Type your answer:",
                height=100,
                placeholder="Explain your answer clearly in your own words...",
                key=input_key,
                disabled=input_disabled,
            )
        else:
            st.caption(
                "Math tips: use fractions like `3/4`, exponents like `x^2`, inequalities like `x <= -4`, or points like `(2, -3)`."
            )
            student_answer = st.text_input(
                "Enter your answer:",
                placeholder="Type your answer here...",
                key=input_key,
                disabled=input_disabled,
            )

        # Action Buttons
        a1, a2, _ = st.columns([1.3, 1.1, 2.2])
        with a1:
            submit_label = (
                "Submit Retry"
                if (not is_diagnostic and practice_fb and not practice_fb.get("is_correct"))
                else "Submit Answer"
            )
            submit_clicked = st.button(
                submit_label,
                type="primary",
                disabled=(not student_answer or input_disabled),
                use_container_width=True,
                key=f"btn_submit_{assessment['id']}_{qid}",
            )
        with a2:
            skip_clicked = st.button(
                "Skip Question",
                type="secondary",
                disabled=input_disabled,
                use_container_width=True,
                key=f"btn_skip_{assessment['id']}_{qid}",
            )

        if submit_clicked and student_answer:
            q_time = max(0.0, time.time() - float(st.session_state[q_start_key]))
            try:
                outcome = assessment_service.submit_answer(
                    assessment_id=assessment["id"],
                    student_id=sid,
                    question_id=qid,
                    student_answer=str(student_answer),
                    hint_used=bool(st.session_state.get(hint_used_key, False)),
                    time_taken_seconds=q_time,
                    elapsed_seconds=elapsed_now,
                )
                if is_diagnostic:
                    st.rerun()
                else:
                    st.session_state[practice_fb_key] = outcome
                    st.rerun()
            except DuplicateSubmissionError:
                st.info("This question was already submitted — moving forward.")
                st.rerun()
            except ServiceError as exc:
                st.error(str(exc))

        if skip_clicked:
            q_time = max(0.0, time.time() - float(st.session_state[q_start_key]))
            assessment_service.skip_question(
                assessment_id=assessment["id"],
                student_id=sid,
                question_id=qid,
                time_taken_seconds=q_time,
                elapsed_seconds=elapsed_now,
            )
            st.session_state.pop(practice_fb_key, None)
            st.rerun()

        # Immediate Feedback Panel (Practice Quiz mode ONLY!)
        if not is_diagnostic and practice_fb:
            st.divider()
            if practice_fb.get("is_correct"):
                tag = (
                    "Independently solved!"
                    if practice_fb.get("independent_correct")
                    else "Solved with practice support!"
                )
                st.success(f"✅ **Correct!** {tag}")
            else:
                st.warning(f"💪 **Keep going — not quite yet.** {practice_fb.get('feedback', '')}")
                if practice_fb.get("step_by_step_solution"):
                    with st.expander("📖 Step-by-Step Solution", expanded=True):
                        for step_line in practice_fb["step_by_step_solution"]:
                            st.markdown(f"- {step_line}")

            if practice_fb.get("needs_review"):
                st.caption("ℹ️ This short answer has been flagged for optional parent/teacher review.")

            p1, p2 = st.columns([1.3, 1.3])
            with p1:
                next_label = (
                    "Finish & View Results →" if cur_idx + 1 >= total_q else "Next Question →"
                )
                if st.button(
                    next_label,
                    type="primary",
                    use_container_width=True,
                    key=f"btn_next_prac_{assessment['id']}_{qid}",
                ):
                    assessment_service.advance_practice_question(
                        assessment["id"], sid, elapsed_seconds=elapsed_now
                    )
                    st.session_state.pop(practice_fb_key, None)
                    st.rerun()
            with p2:
                if not practice_fb.get("is_correct"):
                    if st.button(
                        "🔁 Try a Similar Question",
                        type="secondary",
                        use_container_width=True,
                        key=f"btn_similar_{assessment['id']}_{qid}",
                    ):
                        with st.spinner("Generating a fresh similar practice question..."):
                            try:
                                assessment_service.request_similar_practice_question(
                                    assessment["id"], sid, qid
                                )
                                st.session_state.pop(practice_fb_key, None)
                                st.toast("Similar practice question ready!", icon="✨")
                                st.rerun()
                            except (LLMServiceError, ServiceError) as exc:
                                st.error(str(exc))
