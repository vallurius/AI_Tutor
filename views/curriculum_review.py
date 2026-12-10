"""Curriculum Review and Editing view allowing parents/students to customize AI curricula safely."""

from __future__ import annotations

from typing import Any, Dict, List

import streamlit as st

from config import TOPIC_DIFFICULTY_LEVELS, is_any_llm_configured
from services.curriculum_service import CurriculumConsentError, CurriculumService
from services.llm_service import LLMServiceError
from services.student_service import ServiceError, StudentService, ValidationError
from views.ui_components import (
    escape_html,
    render_ai_consent_panel,
    render_difficulty_badge,
    render_guided_pipeline_bar,
)


def render_curriculum_review(
    student: Dict[str, Any],
    student_service: StudentService,
    curriculum_service: CurriculumService,
) -> None:
    """Render curriculum editing tools that preserve user-approved changes across regenerations."""
    sid = student["id"]
    render_guided_pipeline_bar(5)

    summaries = curriculum_service.list_curriculum_summaries(sid)
    all_subjects: List[str] = list(student.get("subjects") or [])
    for s in summaries:
        if s["subject"] not in all_subjects:
            all_subjects.append(s["subject"])

    st.markdown(
        f"""
        <div class="em-hero">
            <div class="em-hero-kicker">Curriculum Review & Customization • {escape_html(student['name'])}</div>
            <h1>Review, Refine & Approve Your Curriculum</h1>
            <p class="em-hero-meta">
                Rename topics, edit descriptions, adjust learning order, add missing topics, or exclude topics outside the exam syllabus.
                User-approved edits are preserved when AI analysis runs again.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not all_subjects:
        st.info("Add subjects in Manage Profile first.")
        return

    default_subj = st.session_state.get("curriculum_selected_subject")
    if default_subj not in all_subjects:
        default_subj = all_subjects[0]

    selected_subject = st.selectbox(
        "Subject to Review & Edit",
        options=all_subjects,
        index=all_subjects.index(default_subj),
        key=f"rev_subj_select_{sid}",
    )
    st.session_state["curriculum_selected_subject"] = selected_subject

    curriculum = curriculum_service.get_curriculum(sid, selected_subject)

    # Top Actions: Add Manual Topic & Regenerate
    top_l, top_r = st.columns([1.4, 1])
    with top_l:
        if st.button(
            "← Back to Curriculum Dashboard",
            use_container_width=True,
            key="rev_back_dash",
        ):
            st.session_state["current_page"] = "curriculum_dashboard"
            st.rerun()
    with top_r:
        llm_ready = is_any_llm_configured() or curriculum_service.llm.is_configured()
        can_regen = bool(student.get("ai_consent_granted")) and llm_ready
        if st.button(
            "🔄 Regenerate AI Analysis (Preserves Edits)",
            disabled=not can_regen,
            use_container_width=True,
            key=f"rev_regen_{sid}",
        ):
            bar = st.progress(0.0, text="Regenerating curriculum while preserving manual edits...")
            try:
                curriculum_service.analyze_subject_curriculum(
                    student_id=sid,
                    subject=selected_subject,
                    force_regenerate=True,
                    on_stage=lambda m, f: bar.progress(min(1.0, max(0.0, f)), text=m),
                )
                bar.empty()
                st.toast("Curriculum regenerated with your manual edits preserved!", icon="✅")
                st.rerun()
            except Exception as exc:
                bar.empty()
                err_names = {cls.__name__ for cls in type(exc).__mro__}
                if err_names & {"CurriculumConsentError", "LLMServiceError", "ServiceError"}:
                    st.error(str(exc))
                else:
                    raise

    if not student.get("ai_consent_granted"):
        render_ai_consent_panel(student, student_service, key_prefix="rev_ai")

    # Add Missing Topic Manually
    with st.expander("➕ Add a Missing Topic Manually", expanded=(curriculum is None)):
        existing_units = [u.name for u in curriculum.units] if curriculum else []
        with st.form(key=f"add_manual_topic_form_{sid}_{selected_subject}"):
            u_col1, u_col2 = st.columns(2)
            with u_col1:
                unit_choice = st.selectbox(
                    "Assign to Existing Unit",
                    options=["+ Create new unit..."] + existing_units,
                )
            with u_col2:
                new_unit_name = st.text_input(
                    "New Unit Name (if creating new)",
                    placeholder="e.g., Unit 5: Trigonometry",
                )

            t_col1, t_col2, t_col3 = st.columns([2, 1, 1])
            with t_col1:
                topic_name = st.text_input("Topic Name *", placeholder="e.g., Right Triangle Ratios")
            with t_col2:
                diff_level = st.selectbox("Est. Difficulty", options=TOPIC_DIFFICULTY_LEVELS, index=1)
            with t_col3:
                study_mins = st.number_input("Est. Minutes", min_value=5, max_value=300, value=30, step=5)

            topic_desc = st.text_area("Topic Description", height=75)
            obj_raw = st.text_input(
                "Learning Objectives (semicolon-separated)",
                placeholder="Define sine, cosine, tangent; Solve right triangles",
            )
            prereq_raw = st.text_input(
                "Prerequisites (comma-separated)",
                placeholder="Pythagorean Theorem, Angle Measurement",
            )
            outside_flag = st.checkbox("Mark as outside exam syllabus", value=False)

            if st.form_submit_button("Add Topic to Curriculum", type="primary"):
                final_unit = (
                    new_unit_name.strip()
                    if unit_choice == "+ Create new unit..."
                    else unit_choice
                )
                try:
                    curriculum_service.add_manual_topic(
                        student_id=sid,
                        subject=selected_subject,
                        unit_name=final_unit,
                        topic_name=topic_name,
                        description=topic_desc,
                        difficulty_level=diff_level,
                        estimated_study_minutes=int(study_mins),
                        learning_objectives=[
                            x.strip() for x in obj_raw.split(";") if x.strip()
                        ],
                        prerequisites=[
                            x.strip() for x in prereq_raw.split(",") if x.strip()
                        ],
                        outside_exam_syllabus=outside_flag,
                    )
                    st.toast("Manual topic added!", icon="✅")
                    st.rerun()
                except (ValidationError, ServiceError) as exc:
                    st.error(str(exc))

    if curriculum is None or not curriculum.units:
        st.info(
            f"No units or topics exist yet for **{selected_subject}**. "
            "Add topics manually above or generate them from your uploaded study materials."
        )
        return

    st.markdown(f"#### Edit Existing Units & Topics ({selected_subject})")

    for unit in curriculum.units:
        st.markdown(f"##### 📘 {unit.name}")
        for topic in sorted(unit.topics, key=lambda t: t.suggested_learning_order):
            tid = topic.topic_id
            status_tags = (
                f"{render_difficulty_badge(topic.difficulty_level)} "
                f'<span class="em-badge em-badge-neutral">Order #{topic.suggested_learning_order}</span>'
            )
            if topic.is_user_edited:
                status_tags += ' <span class="em-badge em-badge-processed">User Edited</span>'
            if topic.outside_exam_syllabus:
                status_tags += ' <span class="em-badge em-badge-ocr">Outside Exam Syllabus</span>'

            with st.expander(f"{topic.suggested_learning_order}. {topic.name}", expanded=False):
                st.markdown(status_tags, unsafe_allow_html=True)

                with st.form(key=f"edit_topic_form_{tid}"):
                    ec1, ec2, ec3, ec4 = st.columns([2.2, 1.1, 0.9, 0.9])
                    with ec1:
                        new_name = st.text_input("Topic Name *", value=topic.name)
                    with ec2:
                        new_diff = st.selectbox(
                            "Est. Difficulty",
                            options=TOPIC_DIFFICULTY_LEVELS,
                            index=TOPIC_DIFFICULTY_LEVELS.index(topic.difficulty_level),
                        )
                    with ec3:
                        new_mins = st.number_input(
                            "Est. Min",
                            min_value=5,
                            max_value=600,
                            value=int(topic.estimated_study_minutes),
                            step=5,
                        )
                    with ec4:
                        new_order = st.number_input(
                            "Order #",
                            min_value=1,
                            max_value=500,
                            value=int(topic.suggested_learning_order),
                            step=1,
                        )

                    new_desc = st.text_area(
                        "Topic Description",
                        value=topic.description,
                        height=80,
                    )
                    new_outside = st.checkbox(
                        "Mark topic as outside the exam syllabus",
                        value=bool(topic.outside_exam_syllabus),
                    )

                    if st.form_submit_button("💾 Save Topic Changes", type="primary"):
                        try:
                            curriculum_service.update_topic(
                                student_id=sid,
                                subject=selected_subject,
                                topic_id=tid,
                                name=new_name,
                                description=new_desc,
                                difficulty_level=new_diff,
                                estimated_study_minutes=int(new_mins),
                                suggested_learning_order=int(new_order),
                                outside_exam_syllabus=new_outside,
                            )
                            st.toast(f"Saved changes to '{new_name}'.", icon="✅")
                            st.rerun()
                        except (ValidationError, ServiceError) as exc:
                            st.error(str(exc))

                # Confirmed Topic Removal
                del_key = f"rev_del_confirm_{tid}"
                if not st.session_state.get(del_key, False):
                    if st.button("🗑️ Remove Topic", key=f"rev_del_btn_{tid}"):
                        st.session_state[del_key] = True
                        st.rerun()
                else:
                    st.warning(f"Confirm removing **{topic.name}** from this curriculum?")
                    dc1, dc2 = st.columns(2)
                    with dc1:
                        if st.button(
                            "Yes, Remove Topic",
                            type="primary",
                            key=f"rev_del_yes_{tid}",
                            use_container_width=True,
                        ):
                            try:
                                curriculum_service.delete_topic(
                                    student_id=sid,
                                    subject=selected_subject,
                                    topic_id=tid,
                                    confirmed=True,
                                )
                                st.session_state.pop(del_key, None)
                                st.toast("Topic removed.", icon="🗑️")
                                st.rerun()
                            except ServiceError as exc:
                                st.error(str(exc))
                    with dc2:
                        if st.button(
                            "Cancel",
                            key=f"rev_del_no_{tid}",
                            use_container_width=True,
                        ):
                            st.session_state.pop(del_key, None)
                            st.rerun()
