"""Developer-only RAG Testing and Vector Indexing Diagnostics view (hidden from regular dashboard)."""

from __future__ import annotations

from typing import Any, Dict, List

import streamlit as st

from config import MATERIAL_TYPES
from services.document_service import DocumentService
from services.llm_service import GroqLLMService
from services.retrieval_service import RetrievalService
from services.student_service import ServiceError, StudentService
from services.vector_store_service import VectorStoreService
from views.ui_components import escape_html, render_metric_card


def render_developer_tools(
    student_service: StudentService,
    document_service: DocumentService,
    retrieval_service: RetrievalService,
    vector_store: VectorStoreService,
    llm_service: GroqLLMService,
) -> None:
    """Render collapsible developer-only RAG retrieval testing and isolation inspector."""
    st.markdown(
        """
        <div class="em-hero">
            <div class="em-hero-kicker">Developer Diagnostics • Internal Only</div>
            <h1>RAG Retrieval & Vector Index Inspector</h1>
            <p class="em-hero-meta">
                Test semantic retrieval, inspect source citations and relevance scores, and verify strict student-level vector isolation.
                This section is hidden from the regular student dashboard.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    students = student_service.list_students()
    if not students:
        st.info("Create at least one student profile and index documents to test RAG retrieval.")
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

    # Student & Subject Selection
    student_map = {s["id"]: s for s in students}
    c1, c2, c3, c4 = st.columns([1.4, 1.2, 1.1, 0.9])
    with c1:
        selected_sid = st.selectbox(
            "Student Profile",
            options=list(student_map.keys()),
            format_func=lambda sid: f"ID {sid}: {student_map[sid]['name']} ({student_map[sid]['grade_level']})",
            key="dev_rag_student",
        )
    selected_student = student_map[selected_sid]
    student_docs = document_service.list_documents(selected_sid)
    subjects = ["All"] + sorted(
        set(selected_student.get("subjects") or []) | {d["subject"] for d in student_docs}
    )

    with c2:
        selected_subject = st.selectbox(
            "Subject Filter",
            options=subjects,
            key=f"dev_rag_subj_{selected_sid}",
        )

    units = ["All"] + document_service.get_unique_units(
        selected_sid, subject="" if selected_subject == "All" else selected_subject
    )
    with c3:
        selected_unit = st.selectbox(
            "Unit Filter",
            options=units,
            key=f"dev_rag_unit_{selected_sid}",
        )
    with c4:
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

    # Student-specific indexing stats & isolation overview
    student_vec_stats = vector_store.get_collection_stats(
        student_id=selected_sid,
        subject=None if selected_subject == "All" else selected_subject,
    )
    other_vectors = max(
        0, global_vec_stats["vector_count"] - vector_store.get_collection_stats(student_id=selected_sid)["vector_count"]
    )
    st.caption(
        f"🔒 **Isolation Check:** Selected filter scope contains **{student_vec_stats['vector_count']}** vector chunk(s) "
        f"for Student ID `{selected_sid}` (**{other_vectors}** chunk(s) belong to other students and are strictly excluded)."
    )

    # Sample Retrieval Query Form (No Chatbot — Pure Retrieval Diagnostic)
    query = st.text_input(
        "Semantic Retrieval Query",
        placeholder="e.g., quadratic formula derivation, Newton's second law, photosynthesis light reactions...",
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
            all_isolated = all(int(h.student_id) == int(last_res["student_id"]) for h in hits)
            if all_isolated:
                st.success(
                    f"✅ {last_res['message']} Verified 100% student-level isolation "
                    f"(all chunks belong to Student ID {last_res['student_id']})."
                )
            else:
                st.error("Isolation verification warning: unexpected student ID encountered.")

            st.markdown("##### Grounded Citations")
            for c in last_res.get("citations") or []:
                st.markdown(f"- 📄 `{c['formatted']}` ({c['material_type']})")

            st.markdown("##### Retrieved Chunks")
            for idx, hit in enumerate(hits, start=1):
                ak_badge = (
                    ' <span class="em-badge em-badge-ocr">Answer Key</span>'
                    if hit.is_answer_key
                    else ""
                )
                st.markdown(
                    f"""
                    <div class="em-card" style="padding:0.85rem 1rem;">
                        <div style="display:flex; justify-content:space-between; align-items:center; gap:0.5rem;">
                            <div>
                                <strong>#{idx} • {escape_html(hit.citation)}</strong> {ak_badge}<br/>
                                <span style="font-size:0.78rem;color:#64748B;">
                                    Chunk ID: <code>{escape_html(hit.chunk_id)}</code> •
                                    Student ID: <code>{hit.student_id}</code> •
                                    Subject: {escape_html(hit.subject)}
                                </span>
                            </div>
                            <div>
                                <span class="em-badge em-badge-processed">Score: {hit.relevance_score:.3f}</span>
                            </div>
                        </div>
                        <div class="em-preview-box" style="margin-top:0.55rem;max-height:180px;">{escape_html(hit.text)}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
