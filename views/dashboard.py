"""Personalized Student Dashboard view for EduMind AI."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import streamlit as st

from config import (
    COMING_SOON_FEATURES,
    CURRICULUM_STATUS_NOT_GENERATED,
    CURRICULUM_STATUS_OUTDATED,
    CURRICULUM_STATUS_READY,
)
from services.curriculum_service import CurriculumService
from services.document_service import DocumentService
from services.lesson_service import LessonService
from views.ui_components import (
    escape_html,
    render_curriculum_status_badge,
    render_metric_card,
)


def render_dashboard(
    student: Dict[str, Any],
    document_service: DocumentService,
    curriculum_service: Optional[CurriculumService] = None,
    lesson_service: Optional[LessonService] = None,
) -> None:
    """Render the personalized student dashboard with metrics, subject cards, and roadmap."""
    if st.session_state.pop("just_completed_onboarding", False):
        st.toast(f"Welcome to EduMind AI, {student['name']}!", icon="🎉")
        st.success(
            f"Setup complete! {student['name']}'s personalized learning workspace is ready."
        )

    stats = document_service.get_student_stats(student["id"])
    subjects: List[str] = list(student.get("subjects") or [])
    counts_by_subject: Dict[str, int] = stats["counts_by_subject"]
    curr_summaries: Dict[str, Dict[str, Any]] = (
        {
            s["subject"]: s
            for s in curriculum_service.list_curriculum_summaries(student["id"])
        }
        if curriculum_service is not None
        else {}
    )

    # Include any extra subjects that have uploaded materials even if later edited
    all_subject_names = list(subjects)
    for doc_subj in counts_by_subject:
        if doc_subj not in all_subject_names:
            all_subject_names.append(doc_subj)

    school_part = f" • {escape_html(student['school_name'])}" if student.get("school_name") else ""
    curr_part = f" • {escape_html(student['curriculum'])}" if student.get("curriculum") else ""
    goal_line = (
        f"Goal: {escape_html(student['learning_goals'])}"
        if student.get("learning_goals")
        else "Keep building your curriculum library to unlock personalized adaptive tutoring."
    )

    pref_pills = "".join(
        f'<span class="em-hero-pill">{escape_html(p)}</span>'
        for p in (student.get("learning_preferences") or [])
    )

    st.markdown(
        f'<div class="em-hero">'
        f'<div class="em-hero-kicker">{escape_html(student["grade_level"])}{school_part}{curr_part}</div>'
        f'<h1>Welcome back, {escape_html(student["name"])}!</h1>'
        f'<p class="em-hero-meta">{goal_line}</p>'
        f'<div class="em-hero-tags">'
        f'<span class="em-hero-pill">🎯 {escape_html(student["difficulty_level"])}</span>'
        f'<span class="em-hero-pill">⏱️ {student["daily_study_duration"]}m study / {student["preferred_break_duration"]}m break</span>'
        f'{pref_pills}'
        f'</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    # 5 Summary Metric Cards
    m1, m2, m3, m4, m5 = st.columns(5)
    with m1:
        render_metric_card(
            label="Student Grade",
            value=student["grade_level"],
            subtitle=student.get("curriculum") or "Active profile",
            accent="",
        )
    with m2:
        render_metric_card(
            label="Total Subjects",
            value=str(len(all_subject_names)),
            subtitle="Curriculum subjects",
            accent="violet",
        )
    with m3:
        render_metric_card(
            label="Study Materials",
            value=str(stats["total_documents"]),
            subtitle="Uploaded files",
            accent="teal",
        )
    with m4:
        render_metric_card(
            label="Processed Docs",
            value=str(stats["processed_documents"]),
            subtitle="Text extracted",
            accent="emerald",
        )
    with m5:
        pending_sub = (
            f"{stats['pending_ocr_documents']} awaiting OCR"
            if stats["pending_ocr_documents"] > 0
            else "All up to date"
        )
        render_metric_card(
            label="Pending Processing",
            value=str(stats["pending_documents"]),
            subtitle=pending_sub,
            accent="amber",
        )

    # Recommended Next Topic & Primary Continue Learning Card (Phase 4)
    recommended = (
        lesson_service.get_recommended_next_topic(student["id"])
        if lesson_service is not None
        else None
    )
    if recommended is not None:
        st.markdown("")
        with st.container(border=True):
            rc1, rc2 = st.columns([3.4, 1.4], vertical_alignment="center")
            with rc1:
                st.markdown(
                    f'<span class="em-badge em-badge-indexed">{escape_html(recommended.priority_tag)}</span> '
                    f'<span style="font-size:0.85rem;color:#64748B;">Recommended Next Topic • {escape_html(recommended.subject)}</span>',
                    unsafe_allow_html=True,
                )
                st.markdown(f"### 🎓 {recommended.topic_name}")
                st.caption(recommended.reason)
            with rc2:
                cta_lbl = "▶ Continue Learning" if recommended.has_active_session else "🚀 Start Learning"
                st.button(
                    cta_lbl,
                    type="primary",
                    use_container_width=True,
                    key="dash_primary_learn_cta",
                    on_click=lambda s=recommended.subject, t=recommended.topic_id, sid_val=recommended.active_session_id: st.session_state.update(
                        {
                            "active_tutor_session_id": sid_val,
                            "tutor_launch_subject": None if sid_val else s,
                            "tutor_launch_topic_id": None if sid_val else t,
                            "current_page": "tutor_workspace",
                        }
                    ),
                )

    # Student Learning Actions (Phase 4 Learning-First Navigation)
    st.markdown(
        '<div class="em-section-header"><div>'
        '<div class="em-section-title">Learning Hub</div>'
        '<div class="em-section-sub">Continue guided learning, check your understanding, or review mistakes</div>'
        '</div></div>',
        unsafe_allow_html=True,
    )

    lh1, lh2, lh3, lh4, lh5 = st.columns(5)
    with lh1:
        st.button(
            "🎓 Continue Learning",
            type="primary",
            use_container_width=True,
            key="dash_nav_curriculum",
            on_click=lambda: st.session_state.update(
                {"current_page": "tutor_workspace"}
            ),
        )
    with lh2:
        st.button(
            "🧭 Take Assessment",
            use_container_width=True,
            key="dash_nav_assess",
            on_click=lambda: st.session_state.update(
                {
                    "assessment_preselect_mode": "Diagnostic Assessment",
                    "current_page": "assessment_setup",
                }
            ),
        )
    with lh3:
        st.button(
            "⚡ Practice Questions",
            use_container_width=True,
            key="dash_nav_practice",
            on_click=lambda: st.session_state.update(
                {
                    "assessment_preselect_mode": "Practice Quiz",
                    "current_page": "assessment_setup",
                }
            ),
        )
    with lh4:
        st.button(
            "🔍 Review Mistakes",
            use_container_width=True,
            key="dash_nav_mistakes",
            on_click=lambda: st.session_state.update({"current_page": "mistake_review"}),
        )
    with lh5:
        st.button(
            "📊 My Progress",
            use_container_width=True,
            key="dash_nav_progress",
            on_click=lambda: st.session_state.update(
                {"current_page": "assessment_history"}
            ),
        )

    # Workspace Management Row
    w1, w2, w3 = st.columns(3)
    with w1:
        st.button(
            "📤 Upload Materials",
            use_container_width=True,
            key="dash_nav_upload",
            on_click=lambda: (
                st.session_state.pop("upload_preselect_subject", None),
                st.session_state.update({"current_page": "upload"}),
            ),
        )
    with w2:
        st.button(
            "📚 Study Material Library",
            use_container_width=True,
            key="dash_nav_library",
            on_click=lambda: (
                st.session_state.pop("library_preselect_subject", None),
                st.session_state.update({"current_page": "library"}),
            ),
        )
    with w3:
        st.button(
            "👤 Manage Profile",
            use_container_width=True,
            key="dash_nav_profile",
            on_click=lambda: st.session_state.update({"current_page": "profile"}),
        )

    # Subject Cards Section
    st.markdown(
        """
        <div class="em-section-header">
            <div>
                <div class="em-section-title">Your Subjects</div>
                <div class="em-section-sub">Study materials organized by subject</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not all_subject_names:
        st.info(
            "No subjects added yet. Open **Manage Profile** to add your curriculum subjects."
        )
    else:
        cols_per_row = 3
        for row_start in range(0, len(all_subject_names), cols_per_row):
            row_subjects = all_subject_names[row_start : row_start + cols_per_row]
            cols = st.columns(cols_per_row)
            for idx, subj in enumerate(row_subjects):
                doc_count = counts_by_subject.get(subj, 0)
                count_label = (
                    "1 study material available"
                    if doc_count == 1
                    else f"{doc_count} study materials available"
                )
                subj_curr = curr_summaries.get(subj)
                curr_status = (
                    subj_curr["status"] if subj_curr else CURRICULUM_STATUS_NOT_GENERATED
                )
                has_curriculum = curr_status in (
                    CURRICULUM_STATUS_READY,
                    CURRICULUM_STATUS_OUTDATED,
                )
                with cols[idx]:
                    st.markdown(
                        f'<div class="em-subject-card">'
                        f'<div style="display:flex;justify-content:space-between;align-items:flex-start;gap:0.4rem;">'
                        f'<div class="em-subject-title">📘 {escape_html(subj)}</div>'
                        f'{render_curriculum_status_badge(curr_status)}'
                        f'</div>'
                        f'<div class="em-subject-count" style="margin-top:0.25rem;">{escape_html(count_label)}</div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
                    b1, b2, b3 = st.columns(3)
                    with b1:
                        if st.button(
                            "Curriculum" if has_curriculum else "Analyze",
                            key=f"dash_subj_curr_{row_start}_{idx}",
                            use_container_width=True,
                        ):
                            if has_curriculum:
                                st.session_state["curriculum_selected_subject"] = subj
                                st.session_state["current_page"] = "curriculum_dashboard"
                            else:
                                st.session_state["processing_preselect_subject"] = subj
                                st.session_state["current_page"] = "processing"
                            st.rerun()
                    with b2:
                        if st.button(
                            "Library",
                            key=f"dash_subj_lib_{row_start}_{idx}",
                            use_container_width=True,
                        ):
                            st.session_state["library_preselect_subject"] = subj
                            st.session_state["current_page"] = "library"
                            st.rerun()
                    with b3:
                        if st.button(
                            "+ Upload",
                            key=f"dash_subj_up_{row_start}_{idx}",
                            use_container_width=True,
                        ):
                            st.session_state["upload_preselect_subject"] = subj
                            st.session_state["current_page"] = "upload"
                            st.rerun()

    # Coming Soon Roadmap Section
    st.markdown(
        """
        <div class="em-section-header" style="margin-top: 1.4rem;">
            <div>
                <div class="em-section-title">Coming Soon • Intelligent Tutoring Features</div>
                <div class="em-section-sub">
                    Upcoming AI capabilities that will build directly on your uploaded curriculum materials
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    for row_start in range(0, len(COMING_SOON_FEATURES), 3):
        row_items = COMING_SOON_FEATURES[row_start : row_start + 3]
        cols = st.columns(3)
        for idx, feat in enumerate(row_items):
            with cols[idx]:
                st.markdown(
                    f"""
                    <div class="em-coming-card">
                        <div class="em-coming-top">
                            <div class="em-coming-title">{feat['icon']} {escape_html(feat['title'])}</div>
                            <span class="em-coming-pill">Coming Soon</span>
                        </div>
                        <p class="em-coming-desc">{escape_html(feat['description'])}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.button(
                    f"Locked ({feat['phase']})",
                    disabled=True,
                    use_container_width=True,
                    key=f"coming_soon_btn_{row_start}_{idx}",
                )
