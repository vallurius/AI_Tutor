"""Study Material Library view with search, filters, preview, edit, download, and deletion."""

from __future__ import annotations

from typing import Any, Dict, List

import streamlit as st

from config import (
    MATERIAL_TYPES,
    STATUS_FAILED,
    STATUS_LABELS,
    STATUS_PENDING,
    STATUS_PENDING_OCR,
    STATUS_PROCESSED,
)
from services.document_service import (
    DocumentAccessError,
    DocumentService,
    DocumentValidationError,
)
from services.student_service import NotFoundError, ServiceError
from utils.file_utils import format_file_size
from views.ui_components import (
    escape_html,
    format_display_date,
    render_document_preview,
    render_indexing_badge,
    render_status_badge,
)


def render_material_library(
    student: Dict[str, Any],
    document_service: DocumentService,
) -> None:
    """Render the student-isolated Study Material Library."""
    sid = student["id"]

    # Support pre-filtering when navigating from a Dashboard subject card
    preselect_subject = st.session_state.pop("library_preselect_subject", None)
    subj_filter_key = f"lib_filter_subject_{sid}"
    if preselect_subject is not None:
        st.session_state[subj_filter_key] = preselect_subject

    all_student_docs = document_service.list_documents(sid)

    st.markdown(
        f"""
        <div class="em-hero">
            <div class="em-hero-kicker">Study Material Library • {escape_html(student['name'])}</div>
            <h1>Your Curriculum Resources ({len(all_student_docs)})</h1>
            <p class="em-hero-meta">
                Search, filter, preview extracted text, update tags, download originals, or manage documents.
                Materials are strictly isolated to {escape_html(student['name'])}'s profile.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not all_student_docs:
        st.info(
            f"{student['name']} hasn't uploaded any study materials yet. "
            "Upload textbooks, notes, or worksheets to start building your library!"
        )
        if st.button("📤 Upload Your First Material", type="primary", key="lib_empty_upload"):
            st.session_state["current_page"] = "upload"
            st.rerun()
        return

    # Build dynamic filter options from student's profile and documents
    subject_set = set(student.get("subjects") or []) | {d["subject"] for d in all_student_docs}
    subject_options = ["All"] + sorted(subject_set)

    unit_options = ["All"] + document_service.get_unique_units(sid)
    type_options = ["All"] + MATERIAL_TYPES
    status_options = [
        "All",
        STATUS_PROCESSED,
        STATUS_PENDING_OCR,
        STATUS_PENDING,
        STATUS_FAILED,
    ]

    # Reset stale subject filter if not in options
    if st.session_state.get(subj_filter_key) not in subject_options:
        st.session_state[subj_filter_key] = "All"

    # Search and Filter Controls
    f1, f2, f3, f4, f5 = st.columns([1.8, 1.1, 1.1, 1.1, 1.0])
    with f1:
        search_query = st.text_input(
            "Search by file name",
            placeholder="Type a file name...",
            key=f"lib_search_{sid}",
        )
    with f2:
        selected_subject = st.selectbox(
            "Subject",
            options=subject_options,
            key=subj_filter_key,
        )
    with f3:
        selected_unit = st.selectbox(
            "Unit / Chapter",
            options=unit_options,
            key=f"lib_filter_unit_{sid}",
        )
    with f4:
        selected_type = st.selectbox(
            "Material Type",
            options=type_options,
            key=f"lib_filter_type_{sid}",
        )
    with f5:
        selected_status = st.selectbox(
            "Status",
            options=status_options,
            format_func=lambda s: "All" if s == "All" else STATUS_LABELS.get(s, s),
            key=f"lib_filter_status_{sid}",
        )

    filtered_docs = document_service.list_documents(
        student_id=sid,
        search_query=search_query,
        subject=selected_subject,
        unit_chapter=selected_unit,
        material_type=selected_type,
        processing_status=selected_status,
    )

    bar_l, bar_r = st.columns([3, 1])
    with bar_l:
        st.caption(
            f"Showing **{len(filtered_docs)}** of **{len(all_student_docs)}** study material(s)."
        )
    with bar_r:
        if st.button("+ Upload More", use_container_width=True, key="lib_top_upload"):
            st.session_state["current_page"] = "upload"
            st.rerun()

    if not filtered_docs:
        st.warning("No study materials match your current search or filter criteria.")
        return

    editable_subjects: List[str] = sorted(subject_set) if subject_set else ["General"]

    # Document Cards
    for doc in filtered_docs:
        _render_document_card(
            doc=doc,
            student_id=sid,
            editable_subjects=editable_subjects,
            document_service=document_service,
        )


def _render_document_card(
    doc: Dict[str, Any],
    student_id: int,
    editable_subjects: List[str],
    document_service: DocumentService,
) -> None:
    """Render an individual document card with preview, edit, download, and confirmed delete."""
    doc_id = doc["id"]
    pages_txt = f"{doc['page_count']} page(s)" if doc.get("page_count") else "N/A"
    unit_txt = escape_html(doc["unit_chapter"]) if doc.get("unit_chapter") else "No unit specified"
    desc_html = (
        f'<div style="font-size:0.84rem;color:#334155;margin-top:0.35rem;">'
        f'{escape_html(doc["description"])}</div>'
        if doc.get("description")
        else ""
    )

    ext_icon = "🖼️" if doc["file_extension"] in (".png", ".jpg", ".jpeg") else "📄"
    ak_badge = (
        ' <span class="em-badge em-badge-ocr">Answer Key</span>'
        if doc.get("is_answer_key")
        else ""
    )

    st.markdown(
        f"""
        <div class="em-card" style="margin-bottom:0.4rem;">
            <div style="display:flex; justify-content:space-between; align-items:flex-start; gap:0.75rem;">
                <div>
                    <div style="font-size:1rem; font-weight:700; color:#0F172A;">
                        {ext_icon} {escape_html(doc['original_filename'])}{ak_badge}
                    </div>
                    <div style="font-size:0.83rem; color:#475569; margin-top:0.2rem;">
                        <strong>{escape_html(doc['subject'])}</strong> • {unit_txt} •
                        {escape_html(doc['material_type'])} •
                        {format_file_size(doc['file_size'])} • {pages_txt} •
                        Uploaded {escape_html(format_display_date(doc['upload_date']))}
                    </div>
                    {desc_html}
                </div>
                <div style="display:flex; gap:0.35rem; flex-wrap:wrap; justify-content:flex-end;">
                    {render_status_badge(doc['processing_status'])}
                    {render_indexing_badge(doc.get('indexing_status', 'not_indexed'))}
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Action bar
    a1, a2, a3, a4 = st.columns([1.2, 1.2, 1.2, 1.1])

    preview_key = f"lib_show_preview_{doc_id}"
    edit_key = f"lib_show_edit_{doc_id}"
    delete_confirm_key = f"lib_confirm_del_{doc_id}"

    with a1:
        preview_open = st.session_state.get(preview_key, False)
        if st.button(
            "Hide Preview" if preview_open else "👁️ Preview Text",
            key=f"btn_prev_{doc_id}",
            use_container_width=True,
        ):
            st.session_state[preview_key] = not preview_open
            st.session_state[edit_key] = False
            st.rerun()

    with a2:
        edit_open = st.session_state.get(edit_key, False)
        if st.button(
            "Close Edit" if edit_open else "✏️ Edit Metadata",
            key=f"btn_edit_{doc_id}",
            use_container_width=True,
        ):
            st.session_state[edit_key] = not edit_open
            st.session_state[preview_key] = False
            st.rerun()

    with a3:
        try:
            raw_bytes, orig_name, mime_type = document_service.get_document_download(
                document_id=doc_id, student_id=student_id
            )
            st.download_button(
                "⬇️ Download",
                data=raw_bytes,
                file_name=orig_name,
                mime=mime_type,
                key=f"btn_dl_{doc_id}",
                use_container_width=True,
            )
        except (DocumentAccessError, NotFoundError, ServiceError):
            st.button(
                "Unavailable",
                disabled=True,
                key=f"btn_dl_err_{doc_id}",
                use_container_width=True,
            )

    with a4:
        if st.button(
            "🗑️ Delete",
            key=f"btn_del_{doc_id}",
            use_container_width=True,
        ):
            st.session_state[delete_confirm_key] = True
            st.rerun()

    # Confirmation banner for delete
    if st.session_state.get(delete_confirm_key, False):
        st.warning(
            f"Are you sure you want to permanently delete **{doc['original_filename']}**?"
        )
        c1, c2 = st.columns([1, 1])
        with c1:
            if st.button(
                "Yes, Delete Permanently",
                type="primary",
                key=f"btn_del_yes_{doc_id}",
                use_container_width=True,
            ):
                try:
                    document_service.delete_document(doc_id, student_id)
                    st.session_state.pop(delete_confirm_key, None)
                    st.session_state.pop(preview_key, None)
                    st.session_state.pop(edit_key, None)
                    st.toast("Document deleted.", icon="🗑️")
                    st.rerun()
                except ServiceError as exc:
                    st.error(str(exc))
        with c2:
            if st.button(
                "Cancel",
                key=f"btn_del_no_{doc_id}",
                use_container_width=True,
            ):
                st.session_state.pop(delete_confirm_key, None)
                st.rerun()

    # Expandable Extracted Content Preview
    if st.session_state.get(preview_key, False):
        with st.container():
            render_document_preview(doc, key_prefix=f"lib_prev_{doc_id}")

    # Inline Metadata Editor
    if st.session_state.get(edit_key, False):
        with st.form(key=f"edit_meta_form_{doc_id}"):
            st.markdown("##### Edit Document Metadata")
            e1, e2, e3 = st.columns(3)
            subj_list = list(editable_subjects)
            if doc["subject"] not in subj_list:
                subj_list.append(doc["subject"])
            with e1:
                new_subject = st.selectbox(
                    "Subject",
                    options=subj_list,
                    index=subj_list.index(doc["subject"]),
                )
            with e2:
                new_unit = st.text_input(
                    "Unit / Chapter",
                    value=doc.get("unit_chapter", ""),
                    max_chars=100,
                )
            with e3:
                type_idx = (
                    MATERIAL_TYPES.index(doc["material_type"])
                    if doc["material_type"] in MATERIAL_TYPES
                    else 0
                )
                new_type = st.selectbox(
                    "Material Type",
                    options=MATERIAL_TYPES,
                    index=type_idx,
                )

            new_desc = st.text_area(
                "Description",
                value=doc.get("description", ""),
                max_chars=500,
                height=75,
            )

            submitted = st.form_submit_button("Save Metadata", type="primary")
            if submitted:
                try:
                    document_service.update_document_metadata(
                        document_id=doc_id,
                        student_id=student_id,
                        subject=new_subject,
                        unit_chapter=new_unit,
                        material_type=new_type,
                        description=new_desc,
                    )
                    st.session_state[edit_key] = False
                    st.toast("Document metadata updated!", icon="✅")
                    st.rerun()
                except (DocumentValidationError, DocumentAccessError, ServiceError) as exc:
                    st.error(str(exc))

    st.markdown("<div style='height:0.35rem;'></div>", unsafe_allow_html=True)
