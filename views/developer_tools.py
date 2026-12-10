"""Developer-only RAG Testing and Document Extraction Diagnostics view (hidden from students)."""

from __future__ import annotations

from typing import Any, Dict, List

import streamlit as st

from config import MATERIAL_TYPES
from services.document_service import DocumentService
from services.llm_service import LLMService
from services.retrieval_service import RetrievalService
from services.student_service import ServiceError, StudentService
from services.vector_store_service import VectorStoreService
from utils.file_utils import format_file_size
from views.ui_components import (
    escape_html,
    format_display_date,
    render_document_preview,
    render_indexing_badge,
    render_metric_card,
    render_status_badge,
)


def render_developer_tools(
    student_service: StudentService,
    document_service: DocumentService,
    retrieval_service: RetrievalService,
    vector_store: VectorStoreService,
    llm_service: LLMService,
) -> None:
    """Render developer-only RAG retrieval testing, isolation check, and document extraction inspector."""
    st.markdown(
        '<div class="em-hero">'
        '<div class="em-hero-kicker">Developer Diagnostics • Internal Only</div>'
        '<h1>RAG Retrieval & Document Extraction Inspector</h1>'
        '<p class="em-hero-meta">'
        'Validate document text extraction, inspect technical indexing metadata, test semantic retrieval, '
        'and verify strict student-level isolation. Hidden from student views.'
        '</p>'
        '</div>',
        unsafe_allow_html=True,
    )

    last_err = st.session_state.get("last_unexpected_error")
    if isinstance(last_err, dict) and last_err.get("error"):
        with st.container(border=True):
            ec1, ec2 = st.columns([4.5, 1], vertical_alignment="center")
            with ec1:
                st.warning(
                    f"**Last Unexpected Page Error** (page `{last_err.get('page', 'unknown')}`): "
                    f"`{last_err['error']}`"
                )
            with ec2:
                if st.button("Clear", key="dev_clear_last_err", use_container_width=True):
                    st.session_state.pop("last_unexpected_error", None)
                    st.rerun()

    students = student_service.list_students()
    if not students:
        st.info("Create at least one student profile and upload materials to inspect RAG and assessments.")
        _render_llm_provider_cost_tab(llm_service=llm_service)
        return

    # Global Vector Store & LLM Usage Stats
    global_vec_stats = vector_store.get_collection_stats()
    usage_stats = llm_service.get_usage_summary()

    s1, s2, s3, s4 = st.columns(4)
    with s1:
        render_metric_card(
            "Total Vectors",
            str(global_vec_stats["vector_count"]),
            global_vec_stats["collection_name"],
        )
    with s2:
        render_metric_card(
            "Embedding Model",
            "MiniLM-L6-v2",
            f"v{global_vec_stats['indexing_version']} (local)",
            accent="teal",
        )
    with s3:
        render_metric_card(
            "LLM Calls / Cache",
            f"{usage_stats['total_calls']} / {usage_stats['cache_hits']}",
            "Total / Cache hits",
            accent="violet",
        )
    with s4:
        render_metric_card(
            "Tracked Tokens",
            str(usage_stats["total_tokens"]),
            f"In: {usage_stats['prompt_tokens']} • Out: {usage_stats['completion_tokens']}",
            accent="sky",
        )

    st.markdown("")

    # Shared Student Selector across both Developer Tools tabs
    student_map = {s["id"]: s for s in students}
    selected_sid = st.selectbox(
        "Inspect Student Profile",
        options=list(student_map.keys()),
        format_func=lambda sid: f"ID {sid}: {student_map[sid]['name']} ({student_map[sid]['grade_level']})",
        key="dev_rag_student",
    )
    selected_student = student_map[selected_sid]
    student_docs = document_service.list_documents(selected_sid)

    tab_rag, tab_extract, tab_assess, tab_llm = st.tabs(
        [
            "🔍 RAG Semantic Retrieval Tester",
            "📄 Document Extraction & Indexing Inspector",
            "🧪 Assessment & Question Diagnostics",
            "💰 LLM Providers, Usage & Costs",
        ]
    )

    with tab_rag:
        _render_rag_tester_tab(
            selected_sid=selected_sid,
            selected_student=selected_student,
            student_docs=student_docs,
            document_service=document_service,
            retrieval_service=retrieval_service,
            vector_store=vector_store,
            global_vec_stats=global_vec_stats,
        )

    with tab_extract:
        _render_extraction_inspector_tab(
            selected_sid=selected_sid,
            student_docs=student_docs,
            vector_store=vector_store,
        )

    with tab_assess:
        _render_assessment_diagnostics_tab(
            selected_sid=selected_sid,
            db_manager=document_service.db,
        )

    with tab_llm:
        _render_llm_provider_cost_tab(llm_service=llm_service)


def _render_rag_tester_tab(
    selected_sid: int,
    selected_student: Dict[str, Any],
    student_docs: List[Dict[str, Any]],
    document_service: DocumentService,
    retrieval_service: RetrievalService,
    vector_store: VectorStoreService,
    global_vec_stats: Dict[str, Any],
) -> None:
    """Semantic retrieval tester with citation inspection and isolation verification."""
    subjects = ["All"] + sorted(
        set(selected_student.get("subjects") or []) | {d["subject"] for d in student_docs}
    )

    c1, c2, c3 = st.columns([1.3, 1.2, 0.8])
    with c1:
        selected_subject = st.selectbox(
            "Subject Filter",
            options=subjects,
            key=f"dev_rag_subj_{selected_sid}",
        )

    units = ["All"] + document_service.get_unique_units(
        selected_sid, subject="" if selected_subject == "All" else selected_subject
    )
    with c2:
        selected_unit = st.selectbox(
            "Unit Filter",
            options=units,
            key=f"dev_rag_unit_{selected_sid}",
        )
    with c3:
        top_k = st.number_input(
            "Top-K",
            min_value=1,
            max_value=20,
            value=5,
            step=1,
            key="dev_rag_topk",
        )

    f1, f2 = st.columns([2, 1])
    with f1:
        material_filter = st.multiselect(
            "Optional Material Type Filter",
            options=MATERIAL_TYPES,
            default=[],
            key="dev_rag_mat_filter",
        )
    with f2:
        exclude_ak = st.checkbox(
            "Exclude Answer Keys",
            value=False,
            key="dev_rag_excl_ak",
        )

    student_vec_stats = vector_store.get_collection_stats(
        student_id=selected_sid,
        subject=None if selected_subject == "All" else selected_subject,
    )
    other_vectors = max(
        0,
        global_vec_stats["vector_count"]
        - vector_store.get_collection_stats(student_id=selected_sid)["vector_count"],
    )
    st.caption(
        f"🔒 **Isolation Check:** Selected scope contains **{student_vec_stats['vector_count']}** vector chunk(s) "
        f"for Student ID `{selected_sid}` (**{other_vectors}** chunk(s) belong to other students and are excluded)."
    )

    query = st.text_input(
        "Semantic Retrieval Query",
        placeholder="e.g., quadratic formula derivation, Newton's second law, photosynthesis...",
        key="dev_rag_query",
    )

    if st.button("🔍 Run Semantic Retrieval", type="primary", key="dev_rag_run"):
        try:
            response = retrieval_service.retrieve(
                student_id=selected_sid,
                query=query,
                subject=None if selected_subject == "All" else selected_subject,
                unit_chapter=None if selected_unit == "All" else selected_unit,
                top_k=int(top_k),
                material_types=material_filter or None,
                exclude_answer_keys=exclude_ak,
            )
            st.session_state["dev_rag_last_result"] = response
        except ServiceError as exc:
            st.error(str(exc))

    last_res: Dict[str, Any] = st.session_state.get("dev_rag_last_result") or {}
    if last_res:
        if not last_res.get("has_results"):
            st.warning(last_res.get("message", "No matching chunks found."))
        else:
            hits = last_res["results"]
            all_isolated = all(
                int(h.student_id) == int(last_res["student_id"]) for h in hits
            )
            if all_isolated:
                st.success(
                    f"✅ {last_res['message']} Verified 100% student-level isolation "
                    f"(all chunks belong to Student ID {last_res['student_id']})."
                )
            else:
                st.error("Isolation verification warning: unexpected student ID encountered.")

            st.markdown("**Grounded Citations**")
            for c in last_res.get("citations") or []:
                st.markdown(f"- 📄 `{c['formatted']}` ({c['material_type']})")

            st.markdown("**Retrieved Chunks**")
            for idx, hit in enumerate(hits, start=1):
                with st.container(border=True):
                    h_l, h_r = st.columns([4, 1])
                    with h_l:
                        ak_txt = " • `Answer Key`" if hit.is_answer_key else ""
                        st.markdown(f"**#{idx} • {hit.citation}**{ak_txt}")
                        st.caption(
                            f"Chunk `{hit.chunk_id}` • Student ID `{hit.student_id}` • Subject: {hit.subject}"
                        )
                    with h_r:
                        st.markdown(
                            f'<span class="em-badge em-badge-processed">Score: {hit.relevance_score:.3f}</span>',
                            unsafe_allow_html=True,
                        )
                    st.markdown(
                        f'<div class="em-preview-box" style="max-height:180px;">{escape_html(hit.text)}</div>',
                        unsafe_allow_html=True,
                    )


def _render_extraction_inspector_tab(
    selected_sid: int,
    student_docs: List[Dict[str, Any]],
    vector_store: VectorStoreService,
) -> None:
    """Developer-only document metadata, indexing telemetry, OCR health, and extracted text preview."""
    from services.ocr_service import OCRService

    ocr_status = OCRService().get_status()
    if ocr_status["available"]:
        st.success(f"✅ Local OCR Engine Ready (`{ocr_status['engine']}`)")
    else:
        st.error(
            f"❌ Local OCR Engine Unavailable (`{ocr_status['engine']}`): "
            f"`{ocr_status['error'] or 'Not installed'}` — "
            "Ensure `rapidocr-onnxruntime` is installed and `packages.txt` includes `libgl1` and `libglib2.0-0` on Linux."
        )

    if not student_docs:
        st.info("No documents uploaded for this student yet.")
        return

    st.caption(
        f"Inspecting **{len(student_docs)}** uploaded document(s) for Student ID `{selected_sid}`. "
        "Technical metadata and extracted text previews are restricted to Developer Tools."
    )

    for doc in student_docs:
        doc_id = doc["id"]
        vec_count = vector_store.count_document_vectors(selected_sid, doc_id)
        with st.container(border=True):
            c_left, c_right = st.columns([3.5, 1.5])
            with c_left:
                st.markdown(f"📄 **{doc['original_filename']}** (Doc ID `{doc_id}`)")
                st.caption(
                    f"Subject: {doc['subject']} • Unit: {doc.get('unit_chapter') or '—'} • "
                    f"Type: {doc['material_type']} • Answer Key: `{doc.get('is_answer_key', False)}`"
                )
                st.caption(
                    f"Size: {format_file_size(doc['file_size'])} • "
                    f"Pages: {doc.get('page_count') if doc.get('page_count') is not None else 'N/A'} • "
                    f"Uploaded: {format_display_date(doc['upload_date'])} • "
                    f"Chunks (DB / Chroma): `{doc.get('chunk_count', 0)}` / `{vec_count}`"
                )
                st.caption(
                    f"Embedding Model: `{doc.get('embedding_model') or '—'}` • "
                    f"Index Version: `{doc.get('indexing_version') or '—'}` • "
                    f"SHA-256: `{doc['content_hash'][:16]}…`"
                )
                if doc.get("indexing_error"):
                    st.error(f"Indexing error: {doc['indexing_error']}")
            with c_right:
                st.markdown(
                    f"{render_status_badge(doc['processing_status'])} "
                    f"{render_indexing_badge(doc.get('indexing_status', 'not_indexed'))}",
                    unsafe_allow_html=True,
                )

            with st.expander("👁️ Inspect Extracted Text Preview", expanded=False):
                render_document_preview(doc, key_prefix=f"dev_extract_{doc_id}")


def _render_assessment_diagnostics_tab(
    selected_sid: int,
    db_manager: Any,
) -> None:
    """Developer-only question cache, validation notes, generation logs, and answer evaluation telemetry."""
    q_stats = db_manager.get_question_bank_stats(student_id=selected_sid)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Cached Questions", str(q_stats["total_questions"]))
    c2.metric("Validated", str(q_stats["valid_questions"]))
    c3.metric("Rejected", str(q_stats["rejected_questions"]))
    c4.metric("Total Reuses", str(q_stats["total_reuses"]))

    st.markdown("##### Recent Question Generation Logs")
    logs = db_manager.list_question_generation_logs(student_id=selected_sid, limit=10)
    if not logs:
        st.caption("No question generation runs recorded yet for this student.")
    else:
        for log in logs:
            with st.container(border=True):
                st.markdown(
                    f"**{log['subject']}** (`{log['status']}`) — "
                    f"Requested: {log['requested_count']} • Valid: {log['valid_count']} • Rejected: {log['rejected_count']}"
                )
                if log.get("error_message"):
                    st.caption(f"Notes: {log['error_message']}")

    st.markdown("##### Assessment Scoring & Answer Evaluation Details")
    assessments = db_manager.list_assessments(selected_sid)
    if not assessments:
        st.caption("No assessments recorded yet for this student.")
        return

    a_map = {a["id"]: a for a in assessments}
    chosen_aid = st.selectbox(
        "Inspect Assessment Session",
        options=list(a_map.keys()),
        format_func=lambda aid: f"#{aid} • {a_map[aid]['subject']} ({a_map[aid]['mode']}) [{a_map[aid]['status']}]",
        key=f"dev_assess_select_{selected_sid}",
    )
    chosen = a_map[chosen_aid]
    questions = db_manager.get_questions_by_ids(chosen["question_ids"], selected_sid)
    answers = {
        a["question_id"]: a
        for a in db_manager.list_assessment_answers(chosen_aid, selected_sid)
    }

    for idx, q in enumerate(questions, start=1):
        ans = answers.get(q["question_id"])
        with st.expander(
            f"Q{idx} [{q['question_type']}] • {q['topic_name']} • Validation: {q['validation_status']}",
            expanded=False,
        ):
            st.markdown(f"**Question:** {q['question_text']}")
            st.markdown(f"**Correct Answer:** `{q['correct_answer']}` | **Graph Spec:** `{bool(q.get('graph_spec'))}`")
            if q.get("validation_notes"):
                st.caption(f"Validation notes: {q['validation_notes']}")
            if q.get("source_references"):
                st.caption(f"RAG Sources: {q['source_references']}")
            if ans:
                st.markdown(
                    f"**Student Answer:** `{ans['student_answer']}` • "
                    f"**Correct:** `{ans['is_correct']}` • "
                    f"**Independent:** `{ans['independent_correct']}` • "
                    f"**Hint Used:** `{ans['hint_used']}` • "
                    f"**Attempts:** `{ans['attempt_count']}`"
                )
                st.caption(
                    f"Eval Method: `{ans['evaluation_method']}` • "
                    f"Confidence: `{ans['evaluation_confidence']}` • "
                    f"Needs Review: `{ans['needs_review']}`"
                )


def _render_llm_provider_cost_tab(llm_service: LLMService) -> None:
    """Display active LLM provider configuration, daily spend limit, and per-provider token/cost usage."""
    status = llm_service.get_provider_status()
    summary = llm_service.get_usage_summary()
    by_provider = llm_service.get_usage_by_provider()

    st.markdown("##### Active Provider & Safety Limits")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Primary Provider", status["active_provider"].upper(), status["active_model"])
    c2.metric(
        "Groq → OpenAI Fallback",
        "Enabled" if status["openai_fallback_enabled"] else "Disabled",
        "Rate-limit fallback",
    )
    c3.metric("Max Output Tokens", str(status["max_output_tokens"]), "Per API call")
    limit = float(status["daily_spend_limit_usd"])
    today = float(status["today_spend_usd"])
    c4.metric(
        "Today's Spend",
        f"${today:.4f}",
        f"Limit: ${limit:.2f} USD" if limit > 0 else "No daily cap",
    )

    if limit > 0:
        pct = min(1.0, today / limit)
        st.progress(pct, text=f"Daily spend cap usage: ${today:.4f} / ${limit:.2f} USD ({pct * 100:.1f}%)")

    with st.container(border=True):
        st.markdown("**Configured Providers** *(API keys are never displayed)*")
        st.markdown(
            f"- **Groq:** `{'Configured' if status['groq_configured'] else 'Not Configured'}` • "
            f"Model: `{status['groq_model']}`\n"
            f"- **OpenAI:** `{'Configured' if status['openai_configured'] else 'Not Configured'}` • "
            f"Model: `{status['openai_model']}`"
        )

    st.markdown("##### API Usage & Estimated Cost by Provider")
    if not by_provider:
        st.info("No LLM API calls recorded yet.")
    else:
        for prov_name, pdata in by_provider.items():
            with st.container(border=True):
                p1, p2, p3, p4 = st.columns(4)
                p1.metric(
                    f"{prov_name.upper()} Calls",
                    str(pdata["total_calls"]),
                    f"{pdata['cache_hits']} cached • {pdata['fallback_calls']} fallback",
                )
                p2.metric("Input Tokens", f"{pdata['prompt_tokens']:,}")
                p3.metric("Output Tokens", f"{pdata['completion_tokens']:,}")
                p4.metric(
                    "Est. Total Cost",
                    f"${pdata['estimated_cost_usd']:.4f}",
                    f"Today: ${pdata['today_spend_usd']:.4f}",
                )

    st.caption(
        f"Cumulative estimated spend across all providers: **${summary['estimated_cost_usd']:.4f} USD** "
        f"({summary['total_calls']} calls, {summary['cache_hits']} cache hits, {summary['fallback_calls']} fallback calls). "
        "Embeddings (`all-MiniLM-L6-v2`), OCR (`RapidOCR`), and math grading (`SymPy`) run 100% locally at $0 API cost."
    )
