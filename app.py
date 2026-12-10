"""EduMind AI — Phase 1 Streamlit Application Entrypoint."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import streamlit as st

import config
from config import APP_NAME, APP_TAGLINE, ensure_directories
from database.db_manager import DatabaseManager
from services.document_processor import DocumentProcessor
from services.document_service import DocumentService
from services.student_service import StudentService
from views.dashboard import render_dashboard
from views.material_library import render_material_library
from views.onboarding import render_onboarding
from views.student_profile import render_student_profile
from views.ui_components import escape_html, inject_custom_css
from views.upload_materials import render_upload_materials

st.set_page_config(
    page_title=f"{APP_NAME} — Adaptive Learning Tutor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def _init_services(
    db_path: str, upload_dir: str, extracted_dir: str
) -> Tuple[StudentService, DocumentService]:
    """Initialize local storage directories, SQLite database, and backend services."""
    from pathlib import Path

    db_p = Path(db_path)
    up_p = Path(upload_dir)
    ex_p = Path(extracted_dir)
    ensure_directories(db_p, up_p, ex_p)
    db_manager = DatabaseManager(db_p)
    student_service = StudentService(
        db_manager=db_manager,
        upload_dir=up_p,
        extracted_dir=ex_p,
    )
    processor = DocumentProcessor()
    document_service = DocumentService(
        db_manager=db_manager,
        processor=processor,
        upload_dir=up_p,
        extracted_dir=ex_p,
    )
    return student_service, document_service


def _render_sidebar(
    completed_students: List[Dict[str, Any]],
    active_student: Optional[Dict[str, Any]],
) -> None:
    """Render branded navigation sidebar with multi-student profile switcher."""
    with st.sidebar:
        st.markdown(
            f"""
            <div class="em-brand-box">
                <div class="em-brand-title">🎓 {escape_html(APP_NAME)}</div>
                <div class="em-brand-sub">{escape_html(APP_TAGLINE)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if completed_students:
            st.markdown("##### Active Student")
            student_map = {s["id"]: s for s in completed_students}
            option_ids = [s["id"] for s in completed_students]

            current_active_id = active_student["id"] if active_student else None
            select_options: List[Optional[int]] = (
                option_ids if current_active_id in student_map else [None] + option_ids
            )
            current_index = (
                select_options.index(current_active_id)
                if current_active_id in select_options
                else 0
            )

            chosen_id = st.selectbox(
                "Switch student profile",
                options=select_options,
                index=current_index,
                format_func=lambda sid: (
                    "— Select a student —"
                    if sid is None
                    else f"{student_map[sid]['name']} ({student_map[sid]['grade_level']})"
                ),
                label_visibility="collapsed",
                key="sidebar_student_switcher",
            )

            if chosen_id is not None and chosen_id != current_active_id:
                st.session_state["active_student_id"] = chosen_id
                st.session_state["current_page"] = "dashboard"
                st.session_state.pop("onboarding_student_id", None)
                st.session_state.pop("onboarding_step", None)
                st.rerun()

        current_page = st.session_state.get("current_page", "onboarding")

        if active_student is not None:
            st.markdown("##### Workspace")
            nav_items = [
                ("dashboard", "🏠 Dashboard"),
                ("upload", "📤 Upload Materials"),
                ("library", "📚 Study Material Library"),
                ("profile", "👤 Manage Profile"),
            ]
            for page_key, label in nav_items:
                btn_type = "primary" if current_page == page_key else "secondary"
                if st.button(
                    label,
                    type=btn_type,
                    use_container_width=True,
                    key=f"side_nav_{page_key}",
                ):
                    st.session_state["current_page"] = page_key
                    st.rerun()

        st.divider()

        if st.button(
            "➕ Add New Student",
            use_container_width=True,
            key="side_add_student",
        ):
            st.session_state["current_page"] = "onboarding"
            st.session_state["onboarding_step"] = 1
            st.session_state.pop("onboarding_student_id", None)
            st.rerun()

        st.markdown("")
        st.caption(
            "🔒 **Phase 1 • Local-Only Mode**\n\n"
            "All student profiles and study materials are stored strictly on your device."
        )


def main() -> None:
    """Run the EduMind AI Streamlit application."""
    inject_custom_css()
    student_service, document_service = _init_services(
        str(config.DATABASE_PATH),
        str(config.UPLOAD_DIR),
        str(config.EXTRACTED_DIR),
    )

    all_students = student_service.list_students()
    completed_students = [s for s in all_students if s["onboarding_completed"]]

    # Resolve currently active student if set
    active_student_id = st.session_state.get("active_student_id")
    active_student: Optional[Dict[str, Any]] = (
        student_service.get_student(int(active_student_id))
        if active_student_id is not None
        else None
    )

    if active_student is None and active_student_id is not None:
        st.session_state.pop("active_student_id", None)

    if "current_page" not in st.session_state:
        st.session_state["current_page"] = "onboarding"

    current_page: str = st.session_state["current_page"]

    # Guard workspace routes if no active student is selected
    if current_page != "onboarding" and active_student is None:
        current_page = "onboarding"
        st.session_state["current_page"] = "onboarding"

    _render_sidebar(completed_students, active_student)

    try:
        if current_page == "onboarding":
            render_onboarding(
                student_service=student_service,
                document_service=document_service,
            )
        elif current_page == "dashboard" and active_student is not None:
            render_dashboard(
                student=active_student,
                document_service=document_service,
            )
        elif current_page == "profile" and active_student is not None:
            render_student_profile(
                student=active_student,
                student_service=student_service,
                document_service=document_service,
            )
        elif current_page == "upload" and active_student is not None:
            render_upload_materials(
                student=active_student,
                document_service=document_service,
                student_service=student_service,
            )
        elif current_page == "library" and active_student is not None:
            render_material_library(
                student=active_student,
                document_service=document_service,
            )
        else:
            render_onboarding(
                student_service=student_service,
                document_service=document_service,
            )
    except Exception:
        st.error(
            "Something unexpected happened while loading this page. "
            "Please refresh or return to the dashboard."
        )


if __name__ == "__main__":
    main()
