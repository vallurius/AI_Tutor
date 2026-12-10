"""Guided 5-step onboarding workflow for EduMind AI."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import streamlit as st

from config import (
    CURRICULUM_SUGGESTIONS,
    DEFAULT_BREAK_MINUTES,
    DEFAULT_DAILY_STUDY_MINUTES,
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
from utils.file_utils import format_file_size
from utils.validators import normalize_subjects, validate_student_basic_info, validate_student_learning_config
from views.ui_components import (
    escape_html,
    render_chip_list,
    render_status_badge,
    render_stepper,
    render_upload_widget,
)


def _reset_onboarding_state() -> None:
    """Clear temporary onboarding session keys."""
    for key in (
        "onboarding_step",
        "onboarding_student_id",
        "onboarding_upload_last_uploaded",
    ):
        st.session_state.pop(key, None)


def _navigate_to_dashboard(student_id: int, completed_now: bool = False) -> None:
    """Set active student and navigate directly to the student dashboard."""
    st.session_state["active_student_id"] = student_id
    st.query_params["student_id"] = str(student_id)
    st.session_state["current_page"] = "dashboard"
    if completed_now:
        st.session_state["just_completed_onboarding"] = True
    _reset_onboarding_state()
    st.rerun()


def render_onboarding(
    student_service: StudentService,
    document_service: DocumentService,
) -> None:
    """Render the guided 5-step onboarding workflow."""
    if "onboarding_step" not in st.session_state:
        st.session_state["onboarding_step"] = 1

    step: int = int(st.session_state["onboarding_step"])
    all_students: List[Dict[str, Any]] = student_service.list_students()
    completed_students = [s for s in all_students if s["onboarding_completed"]]
    draft_students = [s for s in all_students if not s["onboarding_completed"]]

    draft_student_id: Optional[int] = st.session_state.get("onboarding_student_id")
    draft_student: Optional[Dict[str, Any]] = (
        student_service.get_student(draft_student_id) if draft_student_id else None
    )

    # Header banner
    st.markdown(
        """
        <div class="em-hero">
            <div class="em-hero-kicker">EduMind AI • Student Setup</div>
            <h1>Set Up Your Personalized Learning Workspace</h1>
            <p class="em-hero-meta">
                Create a student profile, tailor study preferences, and organize curriculum materials locally in minutes.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    render_stepper(step)

    if step == 1:
        _render_step_1_profile(
            student_service, completed_students, draft_students, draft_student
        )
    elif step == 2:
        if draft_student is None:
            st.session_state["onboarding_step"] = 1
            st.rerun()
        _render_step_2_preferences(student_service, draft_student)
    elif step == 3:
        if draft_student is None:
            st.session_state["onboarding_step"] = 1
            st.rerun()
        _render_step_3_upload(student_service, document_service, draft_student)
    elif step == 4:
        if draft_student is None:
            st.session_state["onboarding_step"] = 1
            st.rerun()
        _render_step_4_review(document_service, draft_student)
    else:
        if draft_student is None:
            st.session_state["onboarding_step"] = 1
            st.rerun()
        _render_step_5_complete(student_service, document_service, draft_student)


def _render_step_1_profile(
    student_service: StudentService,
    completed_students: List[Dict[str, Any]],
    draft_students: List[Dict[str, Any]],
    draft_student: Optional[Dict[str, Any]],
) -> None:
    """Step 1: Select an existing returning/draft student or create a new student profile."""
    if completed_students and draft_student is None:
        st.markdown("#### 👋 Returning Students")
        st.caption(
            "Already set up a profile? Select a student below to go directly to their dashboard."
        )
        cols = st.columns(min(3, len(completed_students)))
        for idx, student in enumerate(completed_students):
            with cols[idx % len(cols)]:
                subj_count = len(student.get("subjects") or [])
                school_line = (
                    f" • {escape_html(student['school_name'])}"
                    if student.get("school_name")
                    else ""
                )
                st.markdown(
                    f"""
                    <div class="em-student-tile">
                        <strong>{escape_html(student['name'])}</strong><br/>
                        <span style="font-size:0.82rem;color:#475569;">
                            {escape_html(student['grade_level'])}{school_line}<br/>
                            {subj_count} subject(s) configured
                        </span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if st.button(
                    f"Open {student['name']}'s Dashboard →",
                    key=f"onb_return_{student['id']}",
                    use_container_width=True,
                ):
                    _navigate_to_dashboard(student["id"], completed_now=False)

        st.divider()

    if draft_students and draft_student is None:
        st.markdown("#### 📝 Resume Unfinished Profile Setup")
        st.caption(
            "These profiles were saved before finishing Step 5. Click to pick up right where you left off."
        )
        dcols = st.columns(min(3, len(draft_students)))
        for idx, student in enumerate(draft_students):
            with dcols[idx % len(dcols)]:
                subj_count = len(student.get("subjects") or [])
                st.markdown(
                    f"""
                    <div class="em-student-tile">
                        <strong>{escape_html(student['name'])}</strong>
                        <span class="em-badge em-badge-ocr" style="margin-left:0.35rem;">In Progress</span><br/>
                        <span style="font-size:0.82rem;color:#475569;">
                            {escape_html(student['grade_level'])} • {subj_count} subject(s)
                        </span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if st.button(
                    f"Resume {student['name']}'s Setup →",
                    key=f"onb_resume_{student['id']}",
                    use_container_width=True,
                ):
                    st.session_state["onboarding_student_id"] = student["id"]
                    st.session_state["onboarding_step"] = 3 if subj_count > 0 else 2
                    st.rerun()

        st.divider()

    st.markdown("#### Step 1: Create Student Profile")
    st.caption(
        "Only essential academic details are collected. No birth date, address, or contact information is required."
    )

    default_name = draft_student["name"] if draft_student else ""
    default_grade = draft_student["grade_level"] if draft_student else "Grade 8"
    default_school = draft_student["school_name"] if draft_student else ""
    default_curr = draft_student["curriculum"] if draft_student else ""

    grade_index = GRADE_LEVELS.index(default_grade) if default_grade in GRADE_LEVELS else 7

    col1, col2 = st.columns(2)
    with col1:
        name = st.text_input(
            "Student Name *",
            value=default_name,
            placeholder="e.g., Maya Patel",
            max_chars=80,
            key="onb_s1_name",
        )
    with col2:
        grade_level = st.selectbox(
            "Grade Level *",
            options=GRADE_LEVELS,
            index=grade_index,
            key="onb_s1_grade",
        )

    col3, col4 = st.columns(2)
    with col3:
        school_name = st.text_input(
            "School Name (optional)",
            value=default_school,
            placeholder="e.g., Lincoln Middle School",
            max_chars=120,
            key="onb_s1_school",
        )
    with col4:
        preset_choice = (
            default_curr
            if default_curr in CURRICULUM_SUGGESTIONS
            else ("Other / Custom" if default_curr else "")
        )
        preset_idx = CURRICULUM_SUGGESTIONS.index(preset_choice)
        selected_curr = st.selectbox(
            "Curriculum or Syllabus (optional)",
            options=CURRICULUM_SUGGESTIONS,
            index=preset_idx,
            format_func=lambda x: "— Select curriculum (optional) —" if x == "" else x,
            key="onb_s1_curr_preset",
        )

    custom_curr = ""
    if selected_curr == "Other / Custom":
        custom_curr = st.text_input(
            "Specify Custom Curriculum or Syllabus",
            value=default_curr if default_curr not in CURRICULUM_SUGGESTIONS else "",
            placeholder="e.g., Texas TEKS, Ontario Curriculum, Montessori",
            max_chars=120,
            key="onb_s1_curr_custom",
        )

    final_curriculum = custom_curr.strip() if selected_curr == "Other / Custom" else selected_curr

    st.markdown(
        '<div class="em-privacy-note">🔒 <strong>Local Privacy First:</strong> '
        "Student profiles and study materials are stored strictly on this device in a local SQLite database. "
        "No student data is sent to external AI services.</div>",
        unsafe_allow_html=True,
    )

    st.markdown("")
    btn_left, btn_right = st.columns([1, 1])
    with btn_left:
        if completed_students and st.session_state.get("active_student_id"):
            if st.button("← Back to Dashboard", key="onb_s1_cancel"):
                _navigate_to_dashboard(int(st.session_state["active_student_id"]))
    with btn_right:
        if st.button(
            "Next: Subjects & Preferences →",
            type="primary",
            use_container_width=True,
            key="onb_s1_next",
        ):
            validation = validate_student_basic_info(
                name=name,
                grade_level=grade_level,
                school_name=school_name,
                curriculum=final_curriculum,
            )
            if not validation.is_valid:
                for err in validation.errors:
                    st.error(err)
                return

            try:
                if draft_student is None:
                    created = student_service.create_student(
                        name=name,
                        grade_level=grade_level,
                        school_name=school_name,
                        curriculum=final_curriculum,
                        subjects=[],
                        learning_preferences=LEARNING_PREFERENCES[:2],
                        difficulty_level="Automatically adaptive",
                        daily_study_duration=DEFAULT_DAILY_STUDY_MINUTES,
                        preferred_break_duration=DEFAULT_BREAK_MINUTES,
                        learning_goals="",
                        onboarding_completed=False,
                        allow_draft=True,
                    )
                    st.session_state["onboarding_student_id"] = created["id"]
                else:
                    student_service.update_student(
                        student_id=draft_student["id"],
                        name=name,
                        grade_level=grade_level,
                        school_name=school_name,
                        curriculum=final_curriculum,
                        subjects=draft_student["subjects"],
                        learning_preferences=draft_student["learning_preferences"],
                        difficulty_level=draft_student["difficulty_level"],
                        daily_study_duration=draft_student["daily_study_duration"],
                        preferred_break_duration=draft_student["preferred_break_duration"],
                        learning_goals=draft_student["learning_goals"],
                        allow_draft=True,
                    )
                st.session_state["onboarding_step"] = 2
                st.rerun()
            except (ValidationError, ServiceError) as exc:
                st.error(str(exc))


def _render_step_2_preferences(
    student_service: StudentService,
    draft_student: Dict[str, Any],
) -> None:
    """Step 2: Configure subjects, learning preferences, difficulty, schedule, and goals."""
    st.markdown(f"#### Step 2: Configure Subjects & Learning Style for {draft_student['name']}")
    st.caption("Personalize how EduMind AI organizes study sessions and future tutoring explanations.")

    existing_subjects = list(draft_student.get("subjects") or [])
    preset_defaults = [s for s in existing_subjects if s in DEFAULT_SUBJECTS]
    custom_existing = [s for s in existing_subjects if s not in DEFAULT_SUBJECTS]

    col_subj1, col_subj2 = st.columns([1.4, 1])
    with col_subj1:
        selected_subjects = st.multiselect(
            "Select Subjects *",
            options=DEFAULT_SUBJECTS,
            default=preset_defaults if preset_defaults else ["Mathematics", "Science"],
            key=f"onb_s2_subjects_{draft_student['id']}",
        )
    with col_subj2:
        custom_subjects_raw = st.text_input(
            "Add Custom Subjects (comma-separated)",
            value=", ".join(custom_existing),
            placeholder="e.g., AP Physics, Robotics",
            key=f"onb_s2_custom_subj_{draft_student['id']}",
        )

    st.markdown("**Learning Preferences *** (choose all that help the student learn best)")
    existing_prefs = list(draft_student.get("learning_preferences") or [])
    pref_cols = st.columns(2)
    chosen_prefs: List[str] = []
    for idx, pref in enumerate(LEARNING_PREFERENCES):
        with pref_cols[idx % 2]:
            checked = st.checkbox(
                pref,
                value=(pref in existing_prefs) if existing_prefs else (idx < 2),
                help=LEARNING_PREFERENCE_DESCRIPTIONS.get(pref, ""),
                key=f"onb_s2_pref_{draft_student['id']}_{idx}",
            )
            st.caption(LEARNING_PREFERENCE_DESCRIPTIONS.get(pref, ""))
            if checked:
                chosen_prefs.append(pref)

    col_diff, col_dur, col_brk = st.columns([1.2, 1, 1])
    with col_diff:
        curr_diff = draft_student.get("difficulty_level", "Automatically adaptive")
        diff_idx = (
            DIFFICULTY_LEVELS.index(curr_diff)
            if curr_diff in DIFFICULTY_LEVELS
            else DIFFICULTY_LEVELS.index("Automatically adaptive")
        )
        difficulty_level = st.selectbox(
            "Preferred Difficulty Level *",
            options=DIFFICULTY_LEVELS,
            index=diff_idx,
            key=f"onb_s2_diff_{draft_student['id']}",
        )
    with col_dur:
        daily_study_duration = st.slider(
            "Daily Study Duration (minutes)",
            min_value=MIN_DAILY_STUDY_MINUTES,
            max_value=MAX_DAILY_STUDY_MINUTES,
            value=int(draft_student.get("daily_study_duration", DEFAULT_DAILY_STUDY_MINUTES)),
            step=5,
            key=f"onb_s2_daily_{draft_student['id']}",
        )
    with col_brk:
        preferred_break_duration = st.slider(
            "Preferred Study Break (minutes)",
            min_value=MIN_BREAK_MINUTES,
            max_value=MAX_BREAK_MINUTES,
            value=int(draft_student.get("preferred_break_duration", DEFAULT_BREAK_MINUTES)),
            step=5,
            key=f"onb_s2_break_{draft_student['id']}",
        )

    learning_goals = st.text_area(
        "Learning Goals",
        value=draft_student.get("learning_goals", ""),
        placeholder="e.g., Master algebra word problems, build confidence in science labs, prepare for midterms...",
        height=85,
        max_chars=1000,
        key=f"onb_s2_goals_{draft_student['id']}",
    )

    btn_back, btn_next = st.columns([1, 1])
    with btn_back:
        if st.button("← Back", use_container_width=True, key="onb_s2_back"):
            st.session_state["onboarding_step"] = 1
            st.rerun()
    with btn_next:
        if st.button(
            "Next: Upload Study Materials →",
            type="primary",
            use_container_width=True,
            key="onb_s2_next",
        ):
            extra_subjects = [
                part.strip() for part in custom_subjects_raw.split(",") if part.strip()
            ]
            combined_subjects = normalize_subjects(list(selected_subjects) + extra_subjects)

            validation = validate_student_learning_config(
                subjects=combined_subjects,
                learning_preferences=chosen_prefs,
                difficulty_level=difficulty_level,
                daily_study_duration=int(daily_study_duration),
                preferred_break_duration=int(preferred_break_duration),
                learning_goals=learning_goals,
            )
            if not validation.is_valid:
                for err in validation.errors:
                    st.error(err)
                return

            try:
                student_service.update_student(
                    student_id=draft_student["id"],
                    name=draft_student["name"],
                    grade_level=draft_student["grade_level"],
                    school_name=draft_student["school_name"],
                    curriculum=draft_student["curriculum"],
                    subjects=combined_subjects,
                    learning_preferences=chosen_prefs,
                    difficulty_level=difficulty_level,
                    daily_study_duration=int(daily_study_duration),
                    preferred_break_duration=int(preferred_break_duration),
                    learning_goals=learning_goals,
                )
                st.session_state["onboarding_step"] = 3
                st.rerun()
            except (ValidationError, ServiceError) as exc:
                st.error(str(exc))


def _render_step_3_upload(
    student_service: StudentService,
    document_service: DocumentService,
    draft_student: Dict[str, Any],
) -> None:
    """Step 3: Upload initial curriculum materials."""
    st.markdown(f"#### Step 3: Upload Study Materials for {draft_student['name']}")
    st.caption(
        "Upload textbooks, notes, worksheets, study guides, or photos of assignments. "
        "You can also skip this step and upload more materials anytime from the dashboard."
    )

    render_upload_widget(
        student=draft_student,
        document_service=document_service,
        student_service=student_service,
        key_prefix="onboarding_upload",
    )

    existing_docs = document_service.list_documents(draft_student["id"])
    if existing_docs:
        st.markdown(f"##### Uploaded So Far ({len(existing_docs)})")
        for doc in existing_docs:
            pages_txt = f"{doc['page_count']} pg" if doc.get("page_count") else "—"
            st.markdown(
                f"- **{escape_html(doc['original_filename'])}** "
                f"({escape_html(doc['subject'])} • {escape_html(doc['material_type'])} • "
                f"{format_file_size(doc['file_size'])} • {pages_txt}) "
                f"{render_status_badge(doc['processing_status'])}",
                unsafe_allow_html=True,
            )
    else:
        st.info("No materials uploaded yet. Add files above, or click **Next** to review your profile.")

    st.markdown("")
    btn_back, btn_next = st.columns([1, 1])
    with btn_back:
        st.button(
            "← Back",
            use_container_width=True,
            key="onb_s3_back",
            on_click=lambda: st.session_state.update({"onboarding_step": 2}),
        )
    with btn_next:
        st.button(
            "Next: Review Setup →",
            type="primary",
            use_container_width=True,
            key="onb_s3_next",
            on_click=lambda: st.session_state.update({"onboarding_step": 4}),
        )


def _render_step_4_review(
    document_service: DocumentService,
    draft_student: Dict[str, Any],
) -> None:
    """Step 4: Review student profile and uploaded study materials before completing."""
    st.markdown("#### Step 4: Review Profile & Uploaded Materials")
    st.caption("Double-check everything looks right before launching the student dashboard.")

    docs = document_service.list_documents(draft_student["id"])
    stats = document_service.get_student_stats(draft_student["id"])

    col_left, col_right = st.columns([1.15, 1])
    with col_left:
        st.markdown('<div class="em-card">', unsafe_allow_html=True)
        st.markdown("##### 👤 Student Profile")
        st.markdown(f"**Name:** {draft_student['name']}")
        st.markdown(f"**Grade Level:** {draft_student['grade_level']}")
        if draft_student.get("school_name"):
            st.markdown(f"**School:** {draft_student['school_name']}")
        if draft_student.get("curriculum"):
            st.markdown(f"**Curriculum / Syllabus:** {draft_student['curriculum']}")
        st.markdown(f"**Difficulty Level:** {draft_student['difficulty_level']}")
        st.markdown(
            f"**Study Schedule:** {draft_student['daily_study_duration']} min/day "
            f"• {draft_student['preferred_break_duration']} min break"
        )
        if draft_student.get("learning_goals"):
            st.markdown(f"**Learning Goals:** {draft_student['learning_goals']}")

        st.markdown("**Subjects:**")
        render_chip_list(draft_student.get("subjects") or [])

        st.markdown("**Learning Preferences:**")
        render_chip_list(draft_student.get("learning_preferences") or [], variant="teal")
        st.markdown("</div>", unsafe_allow_html=True)

        edit_c1, edit_c2 = st.columns(2)
        with edit_c1:
            st.button(
                "Edit Basic Info",
                use_container_width=True,
                key="onb_s4_edit1",
                on_click=lambda: st.session_state.update({"onboarding_step": 1}),
            )
        with edit_c2:
            st.button(
                "Edit Preferences",
                use_container_width=True,
                key="onb_s4_edit2",
                on_click=lambda: st.session_state.update({"onboarding_step": 2}),
            )

    with col_right:
        st.markdown('<div class="em-card">', unsafe_allow_html=True)
        st.markdown(f"##### 📚 Uploaded Materials ({stats['total_documents']})")
        st.markdown(
            f"- **Processed & ready:** {stats['processed_documents']}\n"
            f"- **Pending OCR / processing:** {stats['pending_documents']}"
        )
        if docs:
            st.divider()
            for doc in docs[:8]:
                st.markdown(
                    f"**{escape_html(doc['original_filename'])}** "
                    f"{render_status_badge(doc['processing_status'])}<br/>"
                    f"<span style='font-size:0.8rem;color:#64748B;'>"
                    f"{escape_html(doc['subject'])} • {escape_html(doc['material_type'])}"
                    f"</span>",
                    unsafe_allow_html=True,
                )
            if len(docs) > 8:
                st.caption(f"+ {len(docs) - 8} more material(s) in library")
        else:
            st.caption("No study materials uploaded yet — you can add them anytime from the dashboard.")
        st.markdown("</div>", unsafe_allow_html=True)

        st.button(
            "Add / Manage Uploads",
            use_container_width=True,
            key="onb_s4_edit3",
            on_click=lambda: st.session_state.update({"onboarding_step": 3}),
        )

    st.markdown("")
    btn_back, btn_next = st.columns([1, 1])
    with btn_back:
        st.button(
            "← Back",
            use_container_width=True,
            key="onb_s4_back",
            on_click=lambda: st.session_state.update({"onboarding_step": 3}),
        )
    with btn_next:
        st.button(
            "Next: Complete Setup →",
            type="primary",
            use_container_width=True,
            key="onb_s4_next",
            on_click=lambda: st.session_state.update({"onboarding_step": 5}),
        )


def _render_step_5_complete(
    student_service: StudentService,
    document_service: DocumentService,
    draft_student: Dict[str, Any],
) -> None:
    """Step 5: Complete onboarding and automatically navigate to the student dashboard."""
    stats = document_service.get_student_stats(draft_student["id"])

    st.markdown(
        f"""
        <div class="em-card" style="text-align:center; padding: 2rem 1.5rem;">
            <div style="font-size:2.6rem; margin-bottom:0.4rem;">🎉</div>
            <h2 style="margin:0 0 0.4rem 0; color:#0F172A;">
                {escape_html(draft_student['name'])}'s Workspace Is Ready!
            </h2>
            <p style="color:#475569; max-width:560px; margin:0 auto 1rem auto; font-size:0.95rem;">
                Profile saved for <strong>{escape_html(draft_student['grade_level'])}</strong> with
                <strong>{len(draft_student.get('subjects') or [])} subject(s)</strong> and
                <strong>{stats['total_documents']} study material(s)</strong> indexed locally.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    btn_back, btn_finish = st.columns([1, 1.4])
    with btn_back:
        st.button(
            "← Back to Review",
            use_container_width=True,
            key="onb_s5_back",
            on_click=lambda: st.session_state.update({"onboarding_step": 4}),
        )
    with btn_finish:
        if st.button(
            "Complete Setup & Open Dashboard →",
            type="primary",
            use_container_width=True,
            key="onb_s5_finish",
        ):
            try:
                student_service.complete_onboarding(draft_student["id"])
                _navigate_to_dashboard(draft_student["id"], completed_now=True)
            except (ValidationError, ServiceError) as exc:
                st.error(str(exc))
