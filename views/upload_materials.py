"""Study Material Upload view for EduMind AI."""

from __future__ import annotations

from typing import Any, Dict, List

import streamlit as st

from services.document_service import DocumentService
from services.student_service import StudentService
from views.ui_components import (
    escape_html,
    is_document_ready_for_learning,
    render_guided_pipeline_bar,
    render_learning_readiness_badge,
    render_upload_widget,
)


def _format_pages(page_count: Any) -> str:
    if page_count is None:
        return ""
    n = int(page_count)
    return "1 page" if n == 1 else f"{n} pages"


def render_upload_materials(
    student: Dict[str, Any],
    document_service: DocumentService,
    student_service: StudentService,
) -> None:
    """Render the dedicated Study Material Upload screen."""
    preselect_subject = st.session_state.pop("upload_preselect_subject", None)
    render_guided_pipeline_bar(2)

    st.markdown(
        f'<div class="em-hero">'
        f'<div class="em-hero-kicker">Upload Study Materials • {escape_html(student["name"])}</div>'
        f'<h1>Add Your Study Materials</h1>'
        f'<p class="em-hero-meta">'
        f'Upload textbooks, class notes, study guides, worksheets, or photos of assignments '
        f'to build your personalized curriculum.'
        f'</p>'
        f'<div class="em-hero-tags">'
        f'<span class="em-hero-pill">PDF • DOCX • TXT • PNG • JPG • JPEG</span>'
        f'<span class="em-hero-pill">Stored locally & privately</span>'
        f'</div>'
        f'</div>',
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

    all_docs = document_service.list_documents(student["id"])
    recent_docs = all_docs[:5]
    ready_docs = [d for d in all_docs if is_document_ready_for_learning(d)]

    head_l, head_r = st.columns([3, 1])
    with head_l:
        st.markdown(f"#### Recently Added for {student['name']}")
    with head_r:
        st.button(
            "Open Full Library →",
            use_container_width=True,
            key="upload_go_lib",
            on_click=lambda: st.session_state.update({"current_page": "library"}),
        )

    if not recent_docs:
        st.caption("No study materials added yet for this student.")
    else:
        for doc in recent_docs:
            ext_icon = "🖼️" if doc["file_extension"] in (".png", ".jpg", ".jpeg") else "📄"
            parts: List[str] = [f"**{doc['subject']}**"]
            if doc.get("unit_chapter"):
                parts.append(str(doc["unit_chapter"]))
            parts.append(str(doc["material_type"]))
            pg = _format_pages(doc.get("page_count"))
            if pg:
                parts.append(pg)

            with st.container(border=True):
                c1, c2 = st.columns([4.2, 1.4], vertical_alignment="center")
                with c1:
                    st.markdown(f"{ext_icon} **{doc['original_filename']}**")
                    st.caption(" • ".join(parts))
                with c2:
                    st.markdown(
                        render_learning_readiness_badge(doc),
                        unsafe_allow_html=True,
                    )

    st.divider()
    nav_l, nav_r = st.columns([1, 1.4])
    with nav_l:
        st.button(
            "← Back to Dashboard",
            use_container_width=True,
            key="upload_back_dash",
            on_click=lambda: st.session_state.update({"current_page": "dashboard"}),
        )
    with nav_r:
        target_subject = ready_docs[0]["subject"] if ready_docs else None
        st.button(
            "✨ Continue to Curriculum Analysis →",
            type="primary",
            disabled=not ready_docs,
            use_container_width=True,
            key="upload_continue_processing",
            on_click=lambda s=target_subject: st.session_state.update(
                {
                    "processing_preselect_subject": s,
                    "current_page": "processing",
                }
            ),
        )
