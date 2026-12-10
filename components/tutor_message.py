"""Clean chronological message card component for the Interactive AI Tutor workspace."""

from __future__ import annotations

from typing import Any, Dict, Optional

import streamlit as st

from components.interactive_graph import render_visualization_widget
from models.tutor_models import TutorResponseModel, VisualizationSpec
from services.visualization_service import VisualizationService
from views.ui_components import escape_html


def render_tutor_message_card(
    message: Dict[str, Any],
    viz_service: VisualizationService,
    is_latest: bool = False,
) -> None:
    """Render one chronological student or tutor message cleanly using native Streamlit containers."""
    msg_id = message.get("id", 0)
    role = message.get("role", "tutor")

    if role == "student":
        with st.container(border=True):
            st.markdown(
                f'<span class="em-badge em-badge-processed">You</span> '
                f'<span style="color:#0F172A;font-weight:500;">{escape_html(message.get("content", ""))}</span>',
                unsafe_allow_html=True,
            )
        return

    structured_raw: Dict[str, Any] = message.get("structured") or {}
    parsed: Optional[TutorResponseModel] = None
    if structured_raw:
        try:
            parsed = TutorResponseModel.model_validate(structured_raw)
        except Exception:
            parsed = None

    with st.container(border=True):
        # Header badge strip: Tutor icon + teaching strategy pill
        strategy = (parsed.teaching_strategy if parsed else "") or message.get("teaching_strategy") or ""
        title = (parsed.title if parsed and parsed.title else "")
        badge_html = '<span class="em-badge em-badge-indexed">🎓 EduMind Tutor</span>'
        if strategy:
            badge_html += f' <span class="em-badge em-badge-ocr">{escape_html(strategy)}</span>'
        st.markdown(badge_html, unsafe_allow_html=True)

        if title:
            st.markdown(f"#### {title}")

        # Main explanation body (Markdown + native LaTeX $...$)
        body_text = (parsed.explanation if parsed and parsed.explanation else message.get("content", ""))
        if body_text:
            st.markdown(body_text)

        if parsed is not None:
            if parsed.why_it_matters:
                st.info(f"🌟 **Why this matters:** {parsed.why_it_matters}")

            if parsed.prerequisite_review:
                with st.expander("🧱 Quick Prerequisite Refresher", expanded=is_latest):
                    st.markdown(parsed.prerequisite_review)

            # Mathematical Expressions rendered cleanly via st.latex
            if parsed.mathematical_expressions:
                for expr in parsed.mathematical_expressions[:4]:
                    cleaned = (expr or "").strip().strip("$").strip()
                    if cleaned:
                        try:
                            st.latex(cleaned)
                        except Exception:
                            st.code(cleaned)

            # Worked Examples
            for ex_idx, ex in enumerate(parsed.worked_examples[:2]):
                with st.container(border=True):
                    st.markdown(f"**📝 {ex.title or f'Worked Example {ex_idx + 1}'}**")
                    if ex.problem:
                        st.markdown(f"**Problem:** {ex.problem}")
                    for step_i, step_txt in enumerate(ex.steps, start=1):
                        st.markdown(f"{step_i}. {step_txt}")
                    if ex.final_answer:
                        st.success(f"**Result:** {ex.final_answer}")
                    if ex.takeaway:
                        st.caption(f"💡 Key takeaway: {ex.takeaway}")

            # Programmatic / Interactive Visualization
            if parsed.visualization is not None:
                viz_spec = (
                    parsed.visualization
                    if isinstance(parsed.visualization, VisualizationSpec)
                    else VisualizationSpec.model_validate(parsed.visualization)
                )
                render_visualization_widget(
                    viz_spec=viz_spec,
                    viz_service=viz_service,
                    key_prefix=f"msg_viz_{msg_id}",
                    allow_interactive=True,
                )

            # Socratic guiding prompt
            if parsed.socratic_prompt:
                st.markdown(f"🤔 **Think about this:** {parsed.socratic_prompt}")

            # Grounded source references vs. supplemental educational examples
            uploaded_refs = [
                r for r in parsed.source_references if r.origin == "uploaded_material" and r.document_name
            ]
            if uploaded_refs:
                ref_labels = []
                for ref in uploaded_refs[:3]:
                    page_txt = f" (p. {ref.page_number})" if ref.page_number else ""
                    unit_txt = f" — {ref.unit_chapter}" if ref.unit_chapter else ""
                    ref_labels.append(f"`{ref.document_name}{unit_txt}{page_txt}`")
                st.caption("📚 **From your study materials:** " + ", ".join(ref_labels))
            if parsed.supplemental_knowledge_note:
                st.caption(f"ℹ️ **Additional teaching note:** {parsed.supplemental_knowledge_note}")
