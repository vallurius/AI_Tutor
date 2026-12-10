"""Study Material Upload view for EduMind AI."""

from __future__ import annotations

from typing import Any, Dict

import streamlit as st

from config import MAX_UPLOAD_SIZE_MB
from services.document_service import DocumentService
from services.student_service import StudentService
from utils.file_utils import format_file_size
from views.ui_components import (
    escape_html,
    format_display_date,
    render_guided_pipeline_bar,
    render_indexing_badge,
    render_status_badge,
    render_upload_widget,
)


def render_upload_materials(
    student: Dict[str, Any],
    document_service: DocumentService,
    student_service: StudentService,
) -> None:
    """Render the dedicated Study Material Upload screen."""
    preselect_subject = st.session_state.pop("upload_preselect_subject", None)
    render_guided_pipeline_bar(2)

    st.markdown(
        f"""
        <div class="em-hero">
            <div class="em-hero-kicker">Upload Study Materials • {escape_html(student['name'])}</div>
            <h1>Add Curriculum Materials to Your Library</h1>
            <p class="em-hero-meta">
                Upload PDFs, Word documents, text notes, or photos of worksheets.
                Text is automatically extracted and preserved page-by-page locally.
            </p>
            <div class="em-hero-tags">
                <span class="em-hero-pill">PDF • DOCX • TXT • PNG • JPG • JPEG</span>
                <span class="em-hero-pill">Max {MAX_UPLOAD_SIZE_MB} MB per file</span>
                <span class="em-hero-pill">Automatic duplicate protection</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    render_upload_widget(
        student=student,
        document_service=document_service,
        student_service=student_service,
        key_prefix=f"upload_page_{student['id']}",
        default_subject=preselect_subject,
    )

    st.divider()

    # Recent uploads summary for quick verification
    recent_docs = document_service.list_documents(student["id"])[:5]
    head_l, head_r = st.columns([3, 1])
    with head_l:
        st.markdown(f"#### Recently Added for {student['name']}")
    with head_r:
        if st.button("Open Full Library →", use_container_width=True, key="upload_go_lib"):
            st.session_state["current_page"] = "library"
            st.rerun()

    if not recent_docs:
        st.caption("No documents uploaded yet for this student.")
    else:
        for doc in recent_docs:
            pages_info = f"{doc['page_count']} page(s)" if doc.get("page_count") else "—"
            unit_info = f" • {escape_html(doc['unit_chapter'])}" if doc.get("unit_chapter") else ""
            st.markdown(
                f"""
                <div class="em-card" style="padding: 0.75rem 1rem; margin-bottom: 0.5rem;">
                    <div style="display:flex; justify-content:space-between; align-items:center; gap:0.5rem;">
                        <div>
                            <strong>📄 {escape_html(doc['original_filename'])}</strong><br/>
                            <span style="font-size:0.82rem; color:#475569;">
                                {escape_html(doc['subject'])}{unit_info} • {escape_html(doc['material_type'])}
                                • {format_file_size(doc['file_size'])} • {pages_info}
                                • {escape_html(format_display_date(doc['upload_date']))}
                            </span>
                        </div>
                        <div>
                            {render_status_badge(doc['processing_status'])}
                            {render_indexing_badge(doc.get('indexing_status', 'not_indexed'))}
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.divider()
    nav_l, nav_r = st.columns([1, 1.3])
    with nav_l:
        if st.button("← Back to Dashboard", use_container_width=True, key="upload_back_dash"):
            st.session_state["current_page"] = "dashboard"
            st.rerun()
    with nav_r:
        has_docs = len(recent_docs) > 0
        if st.button(
            "Continue: Index & Analyze Curriculum →",
            type="primary",
            disabled=not has_docs,
            use_container_width=True,
            key="upload_continue_processing",
        ):
            if recent_docs:
                st.session_state["processing_preselect_subject"] = recent_docs[0]["subject"]
            st.session_state["current_page"] = "processing"
            st.rerun()
