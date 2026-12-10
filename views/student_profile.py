"""Student Profile Management view (edit, switch, create, and delete with confirmation)."""

from __future__ import annotations

from typing import Any, Dict, List

import streamlit as st

from config import (
    CURRICULUM_SUGGESTIONS,
    DEFAULT_SUBJECTS,
    DIFFICULTY_LEVELS,
    GRADE_LEVELS,
    LEARNING_PREFERENCE_DESCRIPTIONS,
    LEARNING_PREFERENCES,
    MAX_BREAK_MINUTES,
    MAX_DAILY_STUDY_MINUTES,
    MIN_BREAK_MINUTES,
    MIN_DAILY_STUDY_MINUTES,
)
from services.document_service import DocumentService
from services.student_service import ServiceError, StudentService, ValidationError
from utils.validators import normalize_subjects
from views.ui_components import escape_html, format_display_date


def render_student_profile(
    student: Dict[str, Any],
    student_service: StudentService,
    document_service: DocumentService,
) -> None:
    """Render profile editing, family profile overview, and safe profile deletion."""
    stats = document_service.get_student_stats(student["id"])

    st.markdown(
        f"""
        <div class="em-hero">
            <div class="em-hero-kicker">Profile Management</div>
            <h1>{escape_html(student['name'])}'s Learning Profile</h1>
            <p class="em-hero-meta">
                Update grade level, subjects, learning style, and study rhythm.
                Created {escape_html(format_display_date(student['created_at']))}.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Edit Profile Form
    sid = student["id"]
    existing_subjects = list(student.get("subjects") or [])
    preset_defaults = [s for s in existing_subjects if s in DEFAULT_SUBJECTS]
    custom_existing = [s for s in existing_subjects if s not in DEFAULT_SUBJECTS]

    default_curr = student.get("curriculum", "")
    curr_preset = (
        default_curr
        if default_curr in CURRICULUM_SUGGESTIONS
        else ("Other / Custom" if default_curr else "")
    )

    with st.container():
        st.markdown("#### Edit Student Details")
        col1, col2 = st.columns(2)
        with col1:
            name = st.text_input(
                "Student Name *",
                value=student["name"],
                max_chars=80,
                key=f"prof_name_{sid}",
            )
        with col2:
            grade_idx = (
                GRADE_LEVELS.index(student["grade_level"])
                if student["grade_level"] in GRADE_LEVELS
                else 0
            )
            grade_level = st.selectbox(
                "Grade Level *",
                options=GRADE_LEVELS,
                index=grade_idx,
                key=f"prof_grade_{sid}",
            )

        col3, col4 = st.columns(2)
        with col3:
            school_name = st.text_input(
                "School Name (optional)",
                value=student.get("school_name", ""),
                max_chars=120,
                key=f"prof_school_{sid}",
            )
        with col4:
            selected_curr = st.selectbox(
                "Curriculum or Syllabus (optional)",
                options=CURRICULUM_SUGGESTIONS,
                index=CURRICULUM_SUGGESTIONS.index(curr_preset),
                format_func=lambda x: "— Select curriculum (optional) —" if x == "" else x,
                key=f"prof_curr_preset_{sid}",
            )

        custom_curr = ""
        if selected_curr == "Other / Custom":
            custom_curr = st.text_input(
                "Custom Curriculum or Syllabus",
                value=default_curr if default_curr not in CURRICULUM_SUGGESTIONS else "",
                max_chars=120,
                key=f"prof_curr_custom_{sid}",
            )
        final_curriculum = (
            custom_curr.strip() if selected_curr == "Other / Custom" else selected_curr
        )

        st.markdown("#### Subjects & Learning Preferences")
        sc1, sc2 = st.columns([1.4, 1])
        with sc1:
            selected_subjects = st.multiselect(
                "Subjects *",
                options=DEFAULT_SUBJECTS,
                default=preset_defaults,
                key=f"prof_subjects_{sid}",
            )
        with sc2:
            custom_subjects_raw = st.text_input(
                "Custom Subjects (comma-separated)",
                value=", ".join(custom_existing),
                placeholder="e.g., Robotics, AP Biology",
                key=f"prof_custom_subj_{sid}",
            )

        existing_prefs = list(student.get("learning_preferences") or [])
        pref_cols = st.columns(2)
        chosen_prefs: List[str] = []
        for idx, pref in enumerate(LEARNING_PREFERENCES):
            with pref_cols[idx % 2]:
                if st.checkbox(
                    pref,
                    value=pref in existing_prefs,
                    help=LEARNING_PREFERENCE_DESCRIPTIONS.get(pref, ""),
                    key=f"prof_pref_{sid}_{idx}",
                ):
                    chosen_prefs.append(pref)

        d1, d2, d3 = st.columns([1.2, 1, 1])
        with d1:
            curr_diff = student.get("difficulty_level", "Automatically adaptive")
            diff_idx = (
                DIFFICULTY_LEVELS.index(curr_diff)
                if curr_diff in DIFFICULTY_LEVELS
                else 3
            )
            difficulty_level = st.selectbox(
                "Preferred Difficulty Level *",
                options=DIFFICULTY_LEVELS,
                index=diff_idx,
                key=f"prof_diff_{sid}",
            )
        with d2:
            daily_study_duration = st.slider(
                "Daily Study Duration (min)",
                min_value=MIN_DAILY_STUDY_MINUTES,
                max_value=MAX_DAILY_STUDY_MINUTES,
                value=int(student.get("daily_study_duration", 45)),
                step=5,
                key=f"prof_daily_{sid}",
            )
        with d3:
            preferred_break_duration = st.slider(
                "Preferred Study Break (min)",
                min_value=MIN_BREAK_MINUTES,
                max_value=MAX_BREAK_MINUTES,
                value=int(student.get("preferred_break_duration", 10)),
                step=5,
                key=f"prof_break_{sid}",
            )

        learning_goals = st.text_area(
            "Learning Goals",
            value=student.get("learning_goals", ""),
            height=90,
            max_chars=1000,
            key=f"prof_goals_{sid}",
        )

        save_col, back_col = st.columns([1, 1])
        with save_col:
            if st.button(
                "💾 Save Profile Changes",
                type="primary",
                use_container_width=True,
                key=f"prof_save_{sid}",
            ):
                extra = [p.strip() for p in custom_subjects_raw.split(",") if p.strip()]
                combined_subjects = normalize_subjects(list(selected_subjects) + extra)
                try:
                    student_service.update_student(
                        student_id=sid,
                        name=name,
                        grade_level=grade_level,
                        school_name=school_name,
                        curriculum=final_curriculum,
                        subjects=combined_subjects,
                        learning_preferences=chosen_prefs,
                        difficulty_level=difficulty_level,
                        daily_study_duration=int(daily_study_duration),
                        preferred_break_duration=int(preferred_break_duration),
                        learning_goals=learning_goals,
                        onboarding_completed=True,
                    )
                    st.toast("Profile updated successfully!", icon="✅")
                    st.success("Your student profile changes have been saved.")
                    st.rerun()
                except (ValidationError, ServiceError) as exc:
                    st.error(str(exc))
        with back_col:
            if st.button(
                "← Return to Dashboard",
                use_container_width=True,
                key=f"prof_back_{sid}",
            ):
                st.session_state["current_page"] = "dashboard"
                st.rerun()

    st.markdown(
        '<div class="em-privacy-note">🔒 <strong>Student Privacy & AI Safeguards:</strong> '
        "Student profiles, uploaded files, embeddings, and vector search stay local on this device. "
        "External Groq AI is used only for academic curriculum analysis after explicit consent, "
        "and never receives student names or school names.</div>",
        unsafe_allow_html=True,
    )

    with st.expander("🛡️ Manage External AI Consent (Groq Curriculum Analysis)", expanded=False):
        currently_granted = bool(student.get("ai_consent_granted"))
        if currently_granted:
            st.success(
                f"Parent / authorized user consent is currently **enabled** "
                f"(recorded {format_display_date(student.get('ai_consent_timestamp', ''))})."
            )
            if st.button("Revoke AI Curriculum Analysis Consent", key=f"prof_revoke_ai_{sid}"):
                student_service.set_ai_consent(sid, granted=False)
                st.toast("AI Curriculum Analysis consent revoked.", icon="🛡️")
                st.rerun()
        else:
            st.info(
                "External AI Curriculum Analysis consent is currently **not enabled**. "
                "Local embeddings and semantic indexing still work locally without external calls."
            )
            if st.button("Grant Parent / Authorized User Consent", key=f"prof_grant_ai_{sid}"):
                student_service.set_ai_consent(sid, granted=True)
                st.toast("AI Curriculum Analysis consent recorded.", icon="✅")
                st.rerun()

    st.divider()

    # Delete Student Profile (explicit confirmation required)
    with st.expander("⚠️ Danger Zone — Delete Student Profile", expanded=False):
        doc_count = stats["total_documents"]
        st.warning(
            f"Deleting **{student['name']}'s** profile will permanently remove their profile, "
            f"**{doc_count} associated study material(s)**, vector embeddings, and saved curricula from this device. "
            "This action cannot be undone."
        )
        confirm_check = st.checkbox(
            f"I understand that {student['name']}'s profile and all {doc_count} uploaded material(s) will be permanently deleted.",
            key=f"prof_del_chk_{sid}",
        )
        confirm_name = st.text_input(
            f"Type '{student['name']}' to confirm deletion",
            placeholder=student["name"],
            key=f"prof_del_name_{sid}",
        )
        can_delete = confirm_check and confirm_name.strip().lower() == student["name"].strip().lower()

        if st.button(
            "🗑️ Permanently Delete Student Profile",
            disabled=not can_delete,
            key=f"prof_del_btn_{sid}",
        ):
            try:
                student_service.delete_student(sid, confirmed=True)
                remaining = student_service.list_students()
                completed_remaining = [s for s in remaining if s["onboarding_completed"]]
                if completed_remaining:
                    st.session_state["active_student_id"] = completed_remaining[0]["id"]
                    st.query_params["student_id"] = str(completed_remaining[0]["id"])
                    st.session_state["current_page"] = "dashboard"
                else:
                    st.session_state.pop("active_student_id", None)
                    st.query_params.pop("student_id", None)
                    st.session_state["current_page"] = "onboarding"
                    st.session_state["onboarding_step"] = 1
                st.toast("Student profile and associated materials deleted.", icon="🗑️")
                st.rerun()
            except ServiceError as exc:
                st.error(str(exc))
