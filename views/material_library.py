"""Student-friendly Study Material Library view focused on learning readiness."""

from __future__ import annotations

from typing import Any, Dict, List

import streamlit as st

from config import MATERIAL_TYPES
from services.document_service import (
    DocumentAccessError,
    DocumentService,
    DocumentValidationError,
)
from services.student_service import ServiceError
from views.ui_components import (
    LEARNING_READINESS_STATUSES,
    escape_html,
    get_learning_readiness_status,
    is_document_ready_for_learning,
    render_learning_readiness_badge,
)


def _format_page_count(page_count: Any) -> str:
    if page_count is None:
        return ""
    count = int(page_count)
    return "1 page" if count == 1 else f"{count} pages"


def render_material_library(
    student: Dict[str, Any],
    document_service: DocumentService,
) -> None:
    """Render the simplified, student-isolated Study Material Library."""
    sid = student["id"]

    # Support pre-filtering when navigating from a Dashboard subject card
    preselect_subject = st.session_state.pop("library_preselect_subject", None)
    subj_filter_key = f"lib_filter_subject_{sid}"
    if preselect_subject is not None:
        st.session_state[subj_filter_key] = preselect_subject

    all_student_docs = document_service.list_documents(sid)
    ready_docs = [d for d in all_student_docs if is_document_ready_for_learning(d)]

    st.markdown(
        f'<div class="em-hero">'
        f'<div class="em-hero-kicker">Study Material Library • {escape_html(student["name"])}</div>'
        f'<h1>Your Learning Materials ({len(all_student_docs)})</h1>'
        f'<p class="em-hero-meta">'
        f'Organize your study resources by subject and unit, then continue to AI Curriculum Analysis.'
        f'</p>'
        f'</div>',
        unsafe_allow_html=True,
    )

    if not all_student_docs:
        st.info(
            f"{student['name']} hasn't added any study materials yet. "
            "Upload notes, textbooks, or worksheets to start building your personalized curriculum."
        )
        st.button(
            "📤 Upload Your First Material",
            type="primary",
            key="lib_empty_upload",
            on_click=lambda: st.session_state.update({"current_page": "upload"}),
        )
        return

    # Dynamic filter options scoped strictly to this student
    subject_set = set(student.get("subjects") or []) | {
        d["subject"] for d in all_student_docs
    }
    subject_options = ["All"] + sorted(subject_set)
    unit_options = ["All"] + document_service.get_unique_units(sid)
    type_options = ["All"] + MATERIAL_TYPES
    readiness_options = ["All"] + LEARNING_READINESS_STATUSES

    if st.session_state.get(subj_filter_key) not in subject_options:
        st.session_state[subj_filter_key] = "All"

    # Compact Search & Filter Row
    f1, f2, f3, f4, f5 = st.columns([1.8, 1.1, 1.1, 1.1, 1.2])
    with f1:
        search_query = st.text_input(
            "Search materials",
            placeholder="Search by document name...",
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
        selected_readiness = st.selectbox(
            "Readiness",
            options=readiness_options,
            key=f"lib_filter_readiness_{sid}",
        )

    filtered_docs = document_service.list_documents(
        student_id=sid,
        search_query=search_query,
        subject=selected_subject,
        unit_chapter=selected_unit,
        material_type=selected_type,
    )
    if selected_readiness != "All":
        filtered_docs = [
            d
            for d in filtered_docs
            if get_learning_readiness_status(d) == selected_readiness
        ]

    bar_l, bar_r = st.columns([3.5, 1])
    with bar_l:
        st.caption(
            f"Showing **{len(filtered_docs)}** of **{len(all_student_docs)}** material(s) "
            f"• **{len(ready_docs)}** ready for learning"
        )
    with bar_r:
        st.button(
            "+ Add Materials",
            use_container_width=True,
            key="lib_top_upload",
            on_click=lambda: st.session_state.update({"current_page": "upload"}),
        )

    if not filtered_docs:
        st.warning("No study materials match your current search or filter criteria.")
    else:
        editable_subjects: List[str] = sorted(subject_set) if subject_set else ["General"]
        for doc in filtered_docs:
            _render_document_card(
                doc=doc,
                student_id=sid,
                editable_subjects=editable_subjects,
                document_service=document_service,
            )

    # Prominent Guided Next-Step CTA when eligible documents are ready
    if ready_docs:
        st.divider()
        target_subject = (
            selected_subject
            if selected_subject != "All"
            and any(d["subject"] == selected_subject for d in ready_docs)
            else ready_docs[0]["subject"]
        )
        cta_l, cta_r = st.columns([2.2, 1.4])
        with cta_l:
            st.markdown(
                f"**{len(ready_docs)} study material(s) are ready for learning.** "
                "Generate or update your personalized curriculum map next."
            )
        with cta_r:
            st.button(
                "✨ Continue to Curriculum Analysis →",
                type="primary",
                use_container_width=True,
                key="lib_continue_curriculum",
                on_click=lambda s=target_subject: st.session_state.update(
                    {
                        "processing_preselect_subject": s,
                        "current_page": "processing",
                    }
                ),
            )


def _render_document_card(
    doc: Dict[str, Any],
    student_id: int,
    editable_subjects: List[str],
    document_service: DocumentService,
) -> None:
    """Render a compact, native Streamlit card with essential learning details and compact actions."""
    doc_id = doc["id"]
    ext_icon = "🖼️" if doc["file_extension"] in (".png", ".jpg", ".jpeg") else "📄"

    meta_parts: List[str] = [f"**{doc['subject']}**"]
    if doc.get("unit_chapter"):
        meta_parts.append(str(doc["unit_chapter"]))
    meta_parts.append(str(doc["material_type"]))
    page_str = _format_page_count(doc.get("page_count"))
    if page_str:
        meta_parts.append(page_str)
    meta_line = " • ".join(meta_parts)

    edit_key = f"lib_show_edit_{doc_id}"
    delete_confirm_key = f"lib_confirm_del_{doc_id}"

    with st.container(border=True):
        info_col, status_col, edit_col, remove_col = st.columns(
            [4.2, 1.5, 1.05, 0.9], vertical_alignment="center"
        )

        with info_col:
            st.markdown(f"{ext_icon} **{doc['original_filename']}**")
            st.caption(meta_line)

        with status_col:
            st.markdown(
                render_learning_readiness_badge(doc),
                unsafe_allow_html=True,
            )

        with edit_col:
            edit_open = st.session_state.get(edit_key, False)
            st.button(
                "Close" if edit_open else "Edit Details",
                type="secondary",
                key=f"btn_edit_{doc_id}",
                on_click=lambda k=edit_key, dk=delete_confirm_key, cur=edit_open: st.session_state.update(
                    {k: not cur, dk: False}
                ),
            )

        with remove_col:
            st.button(
                "Remove",
                type="secondary",
                key=f"btn_del_{doc_id}",
                on_click=lambda dk=delete_confirm_key, ek=edit_key: st.session_state.update(
                    {dk: True, ek: False}
                ),
            )

        # Helpful note & 1-click local OCR retry when a document needs attention
        if get_learning_readiness_status(doc) == "Needs Attention":
            att_l, att_r = st.columns([3.8, 1.3], vertical_alignment="center")
            with att_l:
                st.caption(
                    "ℹ️ No readable text has been extracted from this file yet. "
                    "Try running local text recognition (OCR), or upload a clearer copy."
                )
            with att_r:
                if st.button(
                    "Run OCR",
                    type="secondary",
                    key=f"btn_ocr_{doc_id}",
                ):
                    with st.spinner("Running local text recognition..."):
                        try:
                            reprocessed = document_service.reprocess_document(
                                doc_id, student_id
                            )
                            if is_document_ready_for_learning(reprocessed):
                                st.toast("Text extracted! Ready for learning.", icon="✅")
                                st.rerun()
                            else:
                                ocr_status = document_service.processor.ocr_service.get_status()
                                if not ocr_status["available"]:
                                    st.error(
                                        "Local OCR engine is not available in this runtime environment. "
                                        "Check Developer Tools → Document Extraction Inspector for details."
                                    )
                                else:
                                    st.warning(
                                        reprocessed.get("status_message")
                                        or "Local OCR could not detect clear readable text in this file."
                                    )
                        except ServiceError as exc:
                            st.error(str(exc))

        # Confirmation dialog for removing a document
        if st.session_state.get(delete_confirm_key, False):
            st.warning(
                f"Remove **{doc['original_filename']}** from your library? This cannot be undone."
            )
            c1, c2, _ = st.columns([1.2, 0.9, 2.5])
            with c1:
                if st.button(
                    "Confirm Remove",
                    type="primary",
                    key=f"btn_del_yes_{doc_id}",
                ):
                    try:
                        document_service.delete_document(doc_id, student_id)
                        st.session_state.pop(delete_confirm_key, None)
                        st.session_state.pop(edit_key, None)
                        st.toast("Material removed.", icon="🗑️")
                        st.rerun()
                    except ServiceError as exc:
                        st.error(str(exc))
            with c2:
                st.button(
                    "Cancel",
                    type="secondary",
                    key=f"btn_del_no_{doc_id}",
                    on_click=lambda dk=delete_confirm_key: st.session_state.pop(dk, None),
                )

        # Inline Edit Details Form
        if st.session_state.get(edit_key, False):
            with st.form(key=f"edit_meta_form_{doc_id}"):
                st.markdown("**Edit Details**")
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

                new_desc = st.text_input(
                    "Notes (optional)",
                    value=doc.get("description", ""),
                    max_chars=500,
                )

                if st.form_submit_button("Save Details", type="primary"):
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
                        st.toast("Details saved!", icon="✅")
                        st.rerun()
                    except (DocumentValidationError, DocumentAccessError, ServiceError) as exc:
                        st.error(str(exc))
