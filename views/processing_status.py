"""Guided Document Indexing and AI Curriculum Analysis view for EduMind AI (Phase 2)."""

from __future__ import annotations

from typing import Any, Dict, List

import streamlit as st

from config import (
    CURRICULUM_STATUS_FAILED,
    CURRICULUM_STATUS_NOT_GENERATED,
    CURRICULUM_STATUS_OUTDATED,
    CURRICULUM_STATUS_READY,
    INDEX_STATUS_INDEXED,
    INDEX_STATUS_NOT_INDEXED,
    INDEX_STATUS_PENDING_OCR,
    is_any_llm_configured,
)
from services.curriculum_service import CurriculumConsentError, CurriculumService
from services.document_service import DocumentService
from services.indexing_service import IndexingService
from services.llm_service import LLMServiceError
from services.student_service import ServiceError, StudentService
from views.ui_components import (
    escape_html,
    format_display_date,
    render_ai_consent_panel,
    render_curriculum_status_badge,
    render_guided_pipeline_bar,
    render_learning_readiness_badge,
    render_metric_card,
)


def render_processing_status(
    student: Dict[str, Any],
    student_service: StudentService,
    document_service: DocumentService,
    indexing_service: IndexingService,
    curriculum_service: CurriculumService,
) -> None:
    """Render the guided Index Materials -> Analyze Curriculum workspace."""
    sid = student["id"]
    docs = document_service.list_documents(sid)
    stats = document_service.get_student_stats(sid)
    curr_summaries = {
        s["subject"]: s for s in curriculum_service.list_curriculum_summaries(sid)
    }

    # Determine active stage on guided bar (3 = Index Materials, 4 = Analyze Curriculum)
    has_indexed = stats["indexed_documents"] > 0
    render_guided_pipeline_bar(4 if has_indexed else 3)

    st.markdown(
        f'<div class="em-hero">'
        f'<div class="em-hero-kicker">Step 3 & 4 • Prepare Materials & Build Curriculum</div>'
        f'<h1>Build {escape_html(student["name"])}\'s Personalized Curriculum</h1>'
        f'<p class="em-hero-meta">'
        f'Prepare your study materials for AI learning and generate a structured curriculum with units, topics, formulas, and a study roadmap.'
        f'</p>'
        f'</div>',
        unsafe_allow_html=True,
    )

    if not docs:
        st.info(
            "No study materials have been uploaded yet. Upload PDFs, Word docs, or notes first."
        )
        if st.button("← Go to Upload Materials", type="primary", key="proc_empty_up"):
            st.session_state["current_page"] = "upload"
            st.rerun()
        return

    # Summary strip (student-friendly copy; technical chunk/embedding telemetry stays in Developer Tools)
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        render_metric_card("Total Materials", str(stats["total_documents"]), "In your library")
    with m2:
        render_metric_card(
            "Prepared for AI",
            str(stats["indexed_documents"]),
            "Ready for semantic search",
            accent="emerald",
        )
    with m3:
        render_metric_card(
            "Waiting to Prepare",
            str(stats["not_indexed_documents"]),
            "Ready for preparation",
            accent="teal",
        )
    with m4:
        render_metric_card(
            "Needs Attention",
            str(stats["pending_ocr_documents"]),
            "Scans/images awaiting OCR",
            accent="amber",
        )

    st.markdown("")

    # Build list of subjects with materials
    doc_subjects = sorted({d["subject"] for d in docs})
    preselect_subject = st.session_state.pop("processing_preselect_subject", None)
    subj_key = f"proc_selected_subject_{sid}"
    if preselect_subject in doc_subjects:
        st.session_state[subj_key] = preselect_subject
    elif st.session_state.get(subj_key) not in doc_subjects:
        st.session_state[subj_key] = doc_subjects[0]

    selected_subject = st.selectbox(
        "Select Subject to Index & Analyze",
        options=doc_subjects,
        key=subj_key,
    )

    subj_docs = [d for d in docs if d["subject"] == selected_subject]
    subj_unindexed = [
        d for d in subj_docs if d["indexing_status"] == INDEX_STATUS_NOT_INDEXED
    ]
    subj_indexed = [
        d for d in subj_docs if d["indexing_status"] == INDEX_STATUS_INDEXED
    ]
    subj_ocr = [
        d for d in subj_docs if d["indexing_status"] == INDEX_STATUS_PENDING_OCR
    ]

    # ------------------------------------------------------------------
    # Stage 3: Local Indexing (ChromaDB + sentence-transformers)
    # ------------------------------------------------------------------
    st.markdown(f"#### Step 3: Local Indexing for {selected_subject}")
    st.caption(
        "Embeddings are computed 100% locally and stored persistently in ChromaDB. "
        "Unchanged indexed documents are skipped automatically; OCR-required files remain Pending OCR."
    )

    idx_c1, idx_c2, idx_c3 = st.columns([1.3, 1.1, 1.1])
    with idx_c1:
        run_index_subject = st.button(
            f"⚡ Index Pending {selected_subject} Materials ({len(subj_unindexed)})",
            type="primary" if subj_unindexed else "secondary",
            use_container_width=True,
            key=f"proc_idx_subj_{sid}",
        )
    with idx_c2:
        run_reindex_subject = st.button(
            f"🔄 Reindex All {selected_subject}",
            use_container_width=True,
            key=f"proc_reidx_subj_{sid}",
        )
    with idx_c3:
        run_index_all = st.button(
            "📦 Index All Subjects",
            use_container_width=True,
            key=f"proc_idx_all_{sid}",
        )

    if run_index_subject or run_reindex_subject or run_index_all:
        progress = st.progress(0.0, text="Loading local embedding model (all-MiniLM-L6-v2)...")

        def _on_idx_progress(done: int, total: int, filename: str, status: str) -> None:
            frac = float(done) / float(max(1, total))
            progress.progress(
                min(1.0, frac),
                text=f"Indexing ({done}/{total}): {filename} [{status}]",
            )

        try:
            if run_reindex_subject:
                summary = indexing_service.reindex_subject(
                    student_id=sid,
                    subject=selected_subject,
                    on_progress=_on_idx_progress,
                )
            elif run_index_all:
                summary = indexing_service.index_student_documents(
                    student_id=sid,
                    subject=None,
                    force_reindex=False,
                    on_progress=_on_idx_progress,
                )
            else:
                summary = indexing_service.index_student_documents(
                    student_id=sid,
                    subject=selected_subject,
                    force_reindex=False,
                    on_progress=_on_idx_progress,
                )
            progress.empty()

            st.success(
                f"Indexing complete: **{summary['indexed']}** newly indexed, "
                f"**{summary['skipped']}** unchanged skipped, "
                f"**{summary['pending_ocr']}** pending OCR, "
                f"**{summary['total_chunks']}** total chunks stored."
            )
            for err in summary.get("errors") or []:
                st.error(err)
            st.rerun()
        except ServiceError as exc:
            progress.empty()
            st.error(str(exc))

    # Document list for selected subject (compact native cards, no technical chunk jargon)
    with st.expander(
        f"View {selected_subject} Materials ({len(subj_docs)} file(s))",
        expanded=len(subj_unindexed) > 0,
    ):
        for doc in subj_docs:
            with st.container(border=True):
                dc1, dc2, dc3 = st.columns([3.8, 1.5, 1.0], vertical_alignment="center")
                page_txt = (
                    f" • {doc['page_count']} page(s)" if doc.get("page_count") else ""
                )
                with dc1:
                    st.markdown(f"📄 **{doc['original_filename']}**")
                    st.caption(f"{doc['material_type']}{page_txt}")
                with dc2:
                    st.markdown(
                        render_learning_readiness_badge(doc),
                        unsafe_allow_html=True,
                    )
                with dc3:
                    if doc["indexing_status"] != INDEX_STATUS_PENDING_OCR:
                        if st.button(
                            "Refresh",
                            type="secondary",
                            key=f"proc_reidx_doc_{doc['id']}",
                        ):
                            res = indexing_service.index_document(
                                student_id=sid,
                                document_id=doc["id"],
                                force_reindex=True,
                            )
                            if res["status"] == INDEX_STATUS_INDEXED:
                                st.toast(f"Refreshed {doc['original_filename']}", icon="✅")
                            else:
                                st.error(res["message"])
                            st.rerun()

    st.divider()

    # ------------------------------------------------------------------
    # Stage 4: AI Curriculum Analysis (Groq)
    # ------------------------------------------------------------------
    st.markdown(f"#### Step 4: AI Curriculum Analysis for {selected_subject}")

    consent_ok = render_ai_consent_panel(
        student=student,
        student_service=student_service,
        key_prefix="proc_ai",
    )

    subj_summary = curr_summaries.get(selected_subject)
    curr_status = (
        subj_summary["status"] if subj_summary else CURRICULUM_STATUS_NOT_GENERATED
    )
    last_analyzed = (
        format_display_date(subj_summary["analyzed_at"])
        if subj_summary and subj_summary.get("analyzed_at")
        else "Not analyzed yet"
    )

    with st.container(border=True):
        st_l, st_r = st.columns([3.5, 1.3], vertical_alignment="center")
        with st_l:
            st.markdown(f"**{selected_subject} Curriculum Status**")
            st.caption(
                f"Prepared materials: {len(subj_indexed)} • "
                f"Needs attention: {len(subj_ocr)} • "
                f"Last analyzed: {last_analyzed}"
            )
        with st_r:
            st.markdown(
                render_curriculum_status_badge(curr_status),
                unsafe_allow_html=True,
            )

    llm_ready = is_any_llm_configured() or curriculum_service.llm.is_configured()
    if not llm_ready:
        st.warning(
            "⚙️ **AI Provider Key Required:** Add `GROQ_API_KEY` or `OPENAI_API_KEY` to your `.env` file "
            "before clicking **Generate Curriculum**. Local indexing and retrieval work without an API key."
        )

    if curr_status == CURRICULUM_STATUS_OUTDATED:
        st.info(
            "Study materials or profile curriculum settings changed since the last analysis. "
            "Click **Update Curriculum** below to refresh while preserving your manual edits."
        )

    btn_label = {
        CURRICULUM_STATUS_OUTDATED: f"🔄 Update {selected_subject} Curriculum",
        CURRICULUM_STATUS_FAILED: f"🔁 Retry {selected_subject} Analysis",
        CURRICULUM_STATUS_READY: f"✨ Re-Analyze {selected_subject} Curriculum",
    }.get(curr_status, f"✨ Generate {selected_subject} Curriculum")

    gen_col, view_col = st.columns([1.4, 1])
    with gen_col:
        trigger_analysis = st.button(
            btn_label,
            type="primary",
            disabled=not (consent_ok and llm_ready),
            use_container_width=True,
            key=f"proc_generate_curr_{sid}",
        )
    with view_col:
        if subj_summary and curr_status in (CURRICULUM_STATUS_READY, CURRICULUM_STATUS_OUTDATED):
            if st.button(
                f"View Existing {selected_subject} Curriculum →",
                use_container_width=True,
                key=f"proc_view_existing_{sid}",
            ):
                st.session_state["curriculum_selected_subject"] = selected_subject
                st.session_state["current_page"] = "curriculum_dashboard"
                st.rerun()

    if trigger_analysis:
        # Automatically index any unindexed readable docs for this subject first so RAG & DB stay aligned
        stage_bar = st.progress(0.0, text="Preparing study materials...")

        try:
            if subj_unindexed:
                stage_bar.progress(0.08, text=f"Indexing {len(subj_unindexed)} unindexed document(s) locally...")
                indexing_service.index_student_documents(
                    student_id=sid,
                    subject=selected_subject,
                    force_reindex=False,
                )

            def _on_stage(msg: str, frac: float) -> None:
                stage_bar.progress(min(1.0, max(0.0, frac)), text=msg)

            force_regen = curr_status == CURRICULUM_STATUS_READY
            curriculum_service.analyze_subject_curriculum(
                student_id=sid,
                subject=selected_subject,
                force_regenerate=force_regen,
                on_stage=_on_stage,
            )
            stage_bar.empty()
            st.session_state["curriculum_selected_subject"] = selected_subject
            st.session_state["just_analyzed_subject"] = selected_subject
            st.session_state["current_page"] = "curriculum_dashboard"
            st.rerun()
        except Exception as exc:
            stage_bar.empty()
            err_names = {cls.__name__ for cls in type(exc).__mro__}
            if err_names & {
                "CurriculumConsentError",
                "LLMServiceError",
                "ServiceError",
            }:
                st.error(str(exc))
                st.caption(
                    "Any completed analysis batches were checkpointed locally. "
                    "You can safely click **Retry** above to resume without losing progress."
                )
            else:
                st.error(
                    "Curriculum analysis could not be completed right now. Please click Retry."
                )

    st.divider()
    nav_l, nav_r = st.columns([1, 1])
    with nav_l:
        if st.button("← Back to Upload Materials", use_container_width=True, key="proc_back_up"):
            st.session_state["current_page"] = "upload"
            st.rerun()
    with nav_r:
        if st.button(
            "Continue to Curriculum Dashboard →",
            use_container_width=True,
            key="proc_next_curr",
        ):
            st.session_state["curriculum_selected_subject"] = selected_subject
            st.session_state["current_page"] = "curriculum_dashboard"
            st.rerun()
