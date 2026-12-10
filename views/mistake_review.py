"""Review My Mistakes view with step-by-step solutions, sources, and Practice retry support."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import streamlit as st

from services.assessment_service import AssessmentService
from services.graph_service import GraphService
from services.llm_service import LLMServiceError
from services.student_service import ServiceError
from views.ui_components import escape_html


def render_mistake_review(
    student: Dict[str, Any],
    assessment_service: AssessmentService,
    graph_service: GraphService,
) -> None:
    """Walk the student through incorrect answers one at a time with clear, encouraging explanations."""
    sid = student["id"]
    aid: Optional[int] = (
        st.session_state.get("review_assessment_id")
        or st.session_state.get("results_assessment_id")
    )

    if aid is None:
        completed = assessment_service.list_assessments(sid, status="completed")
        if completed:
            aid = completed[0]["id"]
            st.session_state["review_assessment_id"] = aid
        else:
            st.info("No completed assessments yet to review.")
            st.button(
                "🚀 Take an Assessment →",
                type="primary",
                key="rev_m_empty",
                on_click=lambda: st.session_state.update({"current_page": "assessment_setup"}),
            )
            return

    data = assessment_service.get_assessment_results(int(aid), sid)
    assessment = data["assessment"]
    incorrect_items: List[Dict[str, Any]] = data["incorrect_items"]

    st.markdown(
        f'<div class="em-hero">'
        f'<div class="em-hero-kicker">Review My Mistakes • {escape_html(assessment["subject"])}</div>'
        f'<h1>Learn From Each Question</h1>'
        f'<p class="em-hero-meta">'
        f'Every mistake is a shortcut to stronger understanding. Step through explanations and source notes below.'
        f'</p>'
        f'</div>',
        unsafe_allow_html=True,
    )

    if not incorrect_items:
        st.success("🌟 Awesome job — there were no incorrect answers in this assessment!")
        st.button(
            "← Back to Results Dashboard",
            type="primary",
            key="rev_m_perfect_back",
            on_click=lambda: st.session_state.update({"current_page": "assessment_results"}),
        )
        return

    idx_key = "review_mistake_index"
    cur_idx = int(st.session_state.get(idx_key, 0))
    cur_idx = max(0, min(len(incorrect_items) - 1, cur_idx))
    st.session_state[idx_key] = cur_idx

    # Navigation Bar between mistakes
    n1, n2, n3 = st.columns([1, 2.2, 1], vertical_alignment="center")
    with n1:
        st.button(
            "← Previous",
            disabled=(cur_idx == 0),
            use_container_width=True,
            key="rev_m_prev",
            on_click=lambda i=cur_idx: st.session_state.update({idx_key: max(0, i - 1)}),
        )
    with n2:
        st.markdown(
            f"<div style='text-align:center;font-weight:700;'>"
            f"Mistake {cur_idx + 1} of {len(incorrect_items)}"
            f"</div>",
            unsafe_allow_html=True,
        )
    with n3:
        st.button(
            "Next →",
            disabled=(cur_idx >= len(incorrect_items) - 1),
            use_container_width=True,
            key="rev_m_next",
            on_click=lambda i=cur_idx, total=len(incorrect_items): st.session_state.update(
                {idx_key: min(total - 1, i + 1)}
            ),
        )

    item = incorrect_items[cur_idx]
    qm = item["question"]
    ans = item["answer"]
    mistake = item.get("mistake") or {}

    with st.container(border=True):
        st.caption(f"{qm.unit_name} • {qm.topic_name} • {qm.difficulty_level}")
        st.markdown(f"#### {qm.question_text}")

        if qm.graph_spec is not None:
            fig = graph_service.build_figure(qm.graph_spec)
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

        c1, c2 = st.columns(2)
        with c1:
            st.error(f"**Your Answer:** {ans['student_answer'] or '(Blank)'}")
        with c2:
            st.success(f"**Correct Answer:** {qm.correct_answer}")

        st.markdown("##### 📖 Step-by-Step Explanation")
        if qm.explanation:
            st.markdown(qm.explanation)
        if qm.step_by_step_solution:
            for step_line in qm.step_by_step_solution:
                st.markdown(f"- {step_line}")

        st.divider()
        m_left, m_right = st.columns(2)
        with m_left:
            st.markdown("**Relevant Concept**")
            st.markdown(mistake.get("relevant_concept") or qm.learning_objective or qm.topic_name)

            category = mistake.get("mistake_category") or "Insufficient evidence to classify"
            basis = mistake.get("evidence_basis") or "single_response_limited"
            basis_label = {
                "confirmed_pattern": "Observed Pattern",
                "ai_inferred": "AI-Inferred Possibility",
                "single_response_limited": "Limited Evidence (Single Question)",
            }.get(basis, "AI-Inferred Possibility")
            st.markdown(
                f'**Possible Reason:** <span class="em-badge em-badge-ocr">{escape_html(category)}</span> '
                f'<span class="em-badge em-badge-neutral">{escape_html(basis_label)}</span>',
                unsafe_allow_html=True,
            )
            if mistake.get("explanation"):
                st.caption(mistake["explanation"])

        with m_right:
            st.markdown("**Recommended Next Action**")
            st.markdown(
                mistake.get("recommended_action")
                or f"Review {qm.topic_name} and try a couple of guided practice problems."
            )

            if qm.source_references:
                st.markdown("**Study Material Reference**")
                for ref in qm.source_references:
                    parts = [ref.document_name]
                    if ref.unit_chapter:
                        parts.append(ref.unit_chapter)
                    if ref.page_number is not None:
                        parts.append(f"Page {ref.page_number}")
                    st.markdown(f"- 📄 {' • '.join(parts)}")

    # Practice Similar Question Action (when reviewing a Practice Quiz)
    st.divider()
    f1, f2 = st.columns([1.2, 1.2])
    with f1:
        st.button(
            "← Back to Results Dashboard",
            use_container_width=True,
            key="rev_m_back_res",
            on_click=lambda: st.session_state.update({"current_page": "assessment_results"}),
        )
    with f2:
        if assessment["mode"] == "Practice Quiz":
            if st.button(
                "🔁 Practice a Similar Question",
                type="primary",
                use_container_width=True,
                key=f"rev_m_similar_{qm.question_id}",
            ):
                with st.spinner("Creating a fresh practice question on this topic..."):
                    try:
                        res = assessment_service.start_assessment(
                            student_id=sid,
                            subject=assessment["subject"],
                            mode="Practice Quiz",
                            selected_unit_ids=[qm.unit_id] if qm.unit_id else None,
                            selected_topic_ids=[qm.topic_id] if qm.topic_id else None,
                            question_count=3,
                            difficulty_setting=qm.difficulty_level,
                        )
                        st.session_state["active_assessment_id"] = res["assessment"]["id"]
                        st.session_state["current_page"] = "assessment_session"
                        st.rerun()
                    except (LLMServiceError, ServiceError) as exc:
                        st.error(str(exc))
        else:
            st.button(
                "⚡ Practice These Topics Now →",
                type="primary",
                use_container_width=True,
                key="rev_m_practice_topics",
                on_click=lambda s=assessment["subject"]: st.session_state.update(
                    {
                        "assessment_preselect_subject": s,
                        "assessment_preselect_mode": "Practice Quiz",
                        "current_page": "assessment_setup",
                    }
                ),
            )
