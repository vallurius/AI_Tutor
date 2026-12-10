"""Diagnostic Assessment and Practice Quiz Setup view (Phase 3)."""

from __future__ import annotations

from typing import Any, Dict, List

import streamlit as st

from config import (
    ASSESSMENT_DIFFICULTY_OPTIONS,
    ASSESSMENT_MODES,
    ASSESSMENT_QUESTION_COUNTS,
    ASSESSMENT_STATUS_IN_PROGRESS,
    ASSESSMENT_STATUS_PAUSED,
    QUESTION_FORMAT_PRESETS,
    is_any_llm_configured,
)
from services.assessment_service import AssessmentService
from services.curriculum_service import CurriculumConsentError, CurriculumService
from services.llm_service import LLMServiceError
from services.student_service import ServiceError, StudentService, ValidationError
from views.ui_components import (
    escape_html,
    format_display_date,
    render_ai_consent_panel,
    render_guided_pipeline_bar,
)


def render_assessment_setup(
    student: Dict[str, Any],
    student_service: StudentService,
    curriculum_service: CurriculumService,
    assessment_service: AssessmentService,
) -> None:
    """Render clean assessment configuration with sensible defaults and a prominent Start button."""
    sid = student["id"]
    render_guided_pipeline_bar(6)

    st.markdown(
        f'<div class="em-hero">'
        f'<div class="em-hero-kicker">Assessment Setup • {escape_html(student["name"])} ({escape_html(student["grade_level"])})</div>'
        f'<h1>Start a Diagnostic Assessment or Practice Quiz</h1>'
        f'<p class="em-hero-meta">'
        f'Check what you already know and discover exactly what to practice next — grounded in your approved curriculum.'
        f'</p>'
        f'</div>',
        unsafe_allow_html=True,
    )

    # Surface any paused or in-progress assessments for 1-click resume
    open_assessments = [
        a
        for a in assessment_service.list_assessments(sid)
        if a["status"] in (ASSESSMENT_STATUS_IN_PROGRESS, ASSESSMENT_STATUS_PAUSED)
    ]
    if open_assessments:
        st.markdown("#### ⏯️ Resume Incomplete Assessment")
        for oa in open_assessments[:3]:
            total_q = len(oa["question_ids"])
            done_q = min(int(oa["current_question_index"]), total_q)
            with st.container(border=True):
                c1, c2 = st.columns([3.8, 1.2], vertical_alignment="center")
                with c1:
                    st.markdown(
                        f"**{oa['subject']} — {oa['mode']}** "
                        f"(`{oa['status'].replace('_', ' ').title()}`)"
                    )
                    st.caption(
                        f"Progress: {done_q}/{total_q} questions • Started {format_display_date(oa['started_at'])}"
                    )
                with c2:
                    if st.button(
                        "Resume →",
                        type="primary",
                        key=f"setup_resume_{oa['id']}",
                        use_container_width=True,
                    ):
                        assessment_service.resume_assessment(oa["id"], sid)
                        st.session_state["active_assessment_id"] = oa["id"]
                        st.session_state["current_page"] = "assessment_session"
                        st.rerun()
        st.divider()

    # Subjects with an analyzed curriculum
    summaries = curriculum_service.list_curriculum_summaries(sid)
    ready_subjects = [s["subject"] for s in summaries if s["topic_count"] > 0]

    if not ready_subjects:
        st.info(
            "Generate a curriculum for at least one subject first so questions can be grounded in your study materials."
        )
        st.button(
            "✨ Go to Curriculum Analysis →",
            type="primary",
            key="setup_goto_proc",
            on_click=lambda: st.session_state.update({"current_page": "processing"}),
        )
        return

    preselect_subj = st.session_state.pop("assessment_preselect_subject", None)
    preselect_mode = st.session_state.pop("assessment_preselect_mode", None)

    subj_key = f"assess_setup_subj_{sid}"
    if preselect_subj in ready_subjects:
        st.session_state[subj_key] = preselect_subj
    elif st.session_state.get(subj_key) not in ready_subjects:
        st.session_state[subj_key] = ready_subjects[0]

    mode_key = f"assess_setup_mode_{sid}"
    if preselect_mode in ASSESSMENT_MODES:
        st.session_state[mode_key] = preselect_mode
    elif st.session_state.get(mode_key) not in ASSESSMENT_MODES:
        st.session_state[mode_key] = ASSESSMENT_MODES[0]

    # Primary Configuration Row
    c1, c2 = st.columns(2)
    with c1:
        selected_subject = st.selectbox(
            "Subject",
            options=ready_subjects,
            key=subj_key,
        )
    with c2:
        selected_mode = st.selectbox(
            "Assessment Mode",
            options=ASSESSMENT_MODES,
            key=mode_key,
        )

    if selected_mode == "Diagnostic Assessment":
        st.caption(
            "🧭 **Diagnostic Assessment:** Independent check with no hints or mid-quiz answers. "
            "Establishes preliminary topic mastery and personalized study recommendations."
        )
    else:
        st.caption(
            "⚡ **Practice Quiz:** Immediate feedback, optional hints, retries, and similar practice questions."
        )

    curriculum = curriculum_service.get_curriculum(sid, selected_subject)
    if curriculum is None or not curriculum.units:
        st.warning("No active units found for this subject.")
        return

    # Unit & Topic Scope (Defaults to All Units / All Topics — minimal friction!)
    active_units = [
        u for u in curriculum.units if any(not t.outside_exam_syllabus for t in u.topics)
    ]
    unit_map = {u.unit_id: u for u in active_units}

    u_col, t_col = st.columns(2)
    with u_col:
        all_units_checked = st.checkbox(
            f"Include all units ({len(active_units)})",
            value=True,
            key=f"assess_all_units_{sid}_{selected_subject}",
        )
        if all_units_checked:
            selected_unit_ids = [u.unit_id for u in active_units]
        else:
            selected_unit_ids = st.multiselect(
                "Select Specific Units",
                options=[u.unit_id for u in active_units],
                default=[active_units[0].unit_id] if active_units else [],
                format_func=lambda uid: unit_map[uid].name,
                key=f"assess_units_ms_{sid}_{selected_subject}",
            )

    eligible_topics = [
        t
        for uid in selected_unit_ids
        if uid in unit_map
        for t in unit_map[uid].topics
        if not t.outside_exam_syllabus
    ]
    topic_map = {t.topic_id: t for t in eligible_topics}

    with t_col:
        all_topics_checked = st.checkbox(
            f"Include all topics in selected units ({len(eligible_topics)})",
            value=True,
            key=f"assess_all_topics_{sid}_{selected_subject}",
        )
        if all_topics_checked:
            selected_topic_ids = [t.topic_id for t in eligible_topics]
        else:
            selected_topic_ids = st.multiselect(
                "Select Specific Topics",
                options=[t.topic_id for t in eligible_topics],
                default=[t.topic_id for t in eligible_topics[:3]],
                format_func=lambda tid: topic_map[tid].name,
                key=f"assess_topics_ms_{sid}_{selected_subject}",
            )

    # Question Count, Difficulty, Format & Optional Timer
    q1, q2, q3 = st.columns([1, 1.2, 1.4])
    with q1:
        question_count = st.selectbox(
            "Number of Questions",
            options=ASSESSMENT_QUESTION_COUNTS,
            index=0,
            key=f"assess_qcount_{sid}",
        )
    with q2:
        difficulty_setting = st.selectbox(
            "Difficulty",
            options=ASSESSMENT_DIFFICULTY_OPTIONS,
            index=0,
            key=f"assess_diff_{sid}",
        )
    with q3:
        question_format = st.selectbox(
            "Question Format",
            options=list(QUESTION_FORMAT_PRESETS.keys()),
            index=0,
            key=f"assess_format_{sid}",
        )

    t1, t2 = st.columns([1.2, 1])
    with t1:
        enable_timer = st.checkbox(
            "Set an optional time limit",
            value=False,
            key=f"assess_timer_on_{sid}",
        )
    with t2:
        time_limit_minutes = (
            int(
                st.number_input(
                    "Time Limit (minutes)",
                    min_value=5,
                    max_value=120,
                    value=max(10, question_count),
                    step=5,
                    key=f"assess_timer_mins_{sid}",
                )
            )
            if enable_timer
            else None
        )

    # Concise Pre-Start Summary Card
    est_minutes = max(5, int(round(question_count * 1.2)))
    topic_preview = ", ".join(
        topic_map[tid].name for tid in selected_topic_ids[:4] if tid in topic_map
    )
    if len(selected_topic_ids) > 4:
        topic_preview += f" (+{len(selected_topic_ids) - 4} more)"

    with st.container(border=True):
        st.markdown("##### 📋 Assessment Summary")
        sc1, sc2, sc3, sc4 = st.columns(4)
        sc1.metric("Subject", selected_subject)
        sc2.metric("Topics", str(len(selected_topic_ids)))
        sc3.metric("Questions", str(question_count))
        sc4.metric("Est. Time", f"~{est_minutes} min")
        if topic_preview:
            st.caption(f"**Selected topics:** {topic_preview}")
        if time_limit_minutes:
            st.caption(f"⏱️ Optional timer set to **{time_limit_minutes} minutes**.")

    # Consent check (only blocks if new Groq generation is required and consent missing)
    consent_ok = render_ai_consent_panel(student, student_service, key_prefix="assess_setup")
    llm_ready = is_any_llm_configured() or assessment_service.generator.llm.is_configured()
    if not llm_ready:
        st.caption(
            "ℹ️ If your question bank doesn't have enough cached questions yet, configure `GROQ_API_KEY` or `OPENAI_API_KEY` in `.env`."
        )

    start_col, back_col = st.columns([1.6, 1])
    with start_col:
        start_clicked = st.button(
            f"🚀 Start {selected_mode}",
            type="primary",
            disabled=(len(selected_topic_ids) == 0),
            use_container_width=True,
            key="assess_start_btn",
        )
    with back_col:
        st.button(
            "← Back to Curriculum",
            use_container_width=True,
            key="assess_setup_back",
            on_click=lambda s=selected_subject: st.session_state.update(
                {"curriculum_selected_subject": s, "current_page": "curriculum_dashboard"}
            ),
        )

    if start_clicked:
        prog = st.progress(0.0, text="Preparing curriculum-grounded questions...")
        try:
            res = assessment_service.start_assessment(
                student_id=sid,
                subject=selected_subject,
                mode=selected_mode,
                selected_unit_ids=selected_unit_ids,
                selected_topic_ids=selected_topic_ids,
                question_count=int(question_count),
                difficulty_setting=difficulty_setting,
                question_format=question_format,
                time_limit_minutes=time_limit_minutes,
                on_progress=lambda msg, frac: prog.progress(
                    min(1.0, max(0.0, frac)), text=msg
                ),
            )
            prog.empty()
            assessment = res["assessment"]
            if res.get("insufficient_topics"):
                st.session_state["assessment_launch_warning"] = (
                    "Limited source material for: "
                    + ", ".join(res["insufficient_topics"])
                )
            st.session_state["active_assessment_id"] = assessment["id"]
            st.session_state["current_page"] = "assessment_session"
            st.rerun()
        except Exception as exc:
            prog.empty()
            # Handle service/LLM errors gracefully even across Streamlit hot-reload class identity shifts
            err_names = {cls.__name__ for cls in type(exc).__mro__}
            if err_names & {
                "CurriculumConsentError",
                "LLMServiceError",
                "ValidationError",
                "ServiceError",
            }:
                st.error(str(exc))
                if not consent_ok:
                    st.caption("Grant consent above to enable AI question generation.")
                else:
                    st.caption(
                        "Any completed question batches were saved locally — click Start again to resume."
                    )
            else:
                raise
