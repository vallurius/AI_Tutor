"""AI Curriculum Dashboard and Interactive Visual Learning Roadmap (Phase 2)."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

import plotly.graph_objects as go
import streamlit as st

from config import (
    CURRICULUM_STATUS_INSUFFICIENT,
    CURRICULUM_STATUS_NOT_GENERATED,
    CURRICULUM_STATUS_OUTDATED,
    CURRICULUM_STATUS_READY,
)
from models.curriculum_models import CurriculumAnalysisModel, TopicModel, UnitModel
from services.curriculum_service import CurriculumService
from services.document_service import DocumentService
from views.ui_components import (
    escape_html,
    format_display_date,
    render_curriculum_status_badge,
    render_difficulty_badge,
    render_guided_pipeline_bar,
    render_metric_card,
)

_UNIT_PALETTE: List[str] = [
    "#4338CA",
    "#0D9488",
    "#7C3AED",
    "#0284C7",
    "#D97706",
    "#059669",
    "#E11D48",
]

_DIFF_BORDER_COLORS: Dict[str, str] = {
    "Beginner": "#16A34A",
    "Intermediate": "#EA580C",
    "Advanced": "#DC2626",
}


def _clean_latex_expr(expr: str) -> str:
    """Strip surrounding $ markers so Streamlit st.latex renders cleanly."""
    cleaned = (expr or "").strip()
    if cleaned.startswith("$$") and cleaned.endswith("$$") and len(cleaned) > 4:
        cleaned = cleaned[2:-2].strip()
    elif cleaned.startswith("$") and cleaned.endswith("$") and len(cleaned) > 2:
        cleaned = cleaned[1:-1].strip()
    return cleaned


def _build_learning_roadmap_figure(curriculum: CurriculumAnalysisModel) -> Optional[go.Figure]:
    """Build an interactive Plotly learning roadmap displaying order, units, and prerequisites."""
    # Collect active (in-syllabus) topics ordered by suggested_learning_order
    ordered_entries: List[Tuple[int, UnitModel, TopicModel]] = []
    for u_idx, unit in enumerate(curriculum.units):
        for topic in unit.topics:
            if not topic.outside_exam_syllabus:
                ordered_entries.append((u_idx, unit, topic))

    if not ordered_entries:
        return None

    ordered_entries.sort(key=lambda pair: (pair[2].suggested_learning_order, pair[0]))

    # Position nodes left-to-right by recommended learning step, grouped on y by unit lane
    unit_names = list(dict.fromkeys(u.name for _, u, _ in ordered_entries))
    unit_to_y = {name: (len(unit_names) - 1 - idx) for idx, name in enumerate(unit_names)}

    pos_by_name: Dict[str, Tuple[float, float]] = {}
    node_coords: List[Tuple[float, float, int, UnitModel, TopicModel]] = []

    for step_idx, (u_idx, unit, topic) in enumerate(ordered_entries):
        x = float(step_idx)
        y = float(unit_to_y[unit.name])
        node_coords.append((x, y, u_idx, unit, topic))
        pos_by_name[re.sub(r"\s+", " ", topic.name.strip().lower())] = (x, y)

    fig = go.Figure()

    # 1. Recommended sequential flow connectors (subtle dashed gray)
    for i in range(len(node_coords) - 1):
        x0, y0, _, _, _ = node_coords[i]
        x1, y1, _, _, _ = node_coords[i + 1]
        fig.add_trace(
            go.Scatter(
                x=[x0, x1],
                y=[y0, y1],
                mode="lines",
                line=dict(color="#CBD5E1", width=2, dash="dot"),
                hoverinfo="skip",
                showlegend=False,
            )
        )

    # 2. Explicit/inferred prerequisite arrows between topics in this curriculum
    annotations: List[Dict[str, Any]] = []
    for x1, y1, _, _, topic in node_coords:
        for prereq in topic.prerequisites:
            p_key = re.sub(r"\s+", " ", prereq.name.strip().lower())
            if p_key in pos_by_name and pos_by_name[p_key] != (x1, y1):
                x0, y0 = pos_by_name[p_key]
                annotations.append(
                    dict(
                        ax=x0,
                        ay=y0,
                        x=x1,
                        y=y1,
                        xref="x",
                        yref="y",
                        axref="x",
                        ayref="y",
                        showarrow=True,
                        arrowhead=3,
                        arrowsize=1.1,
                        arrowwidth=2,
                        arrowcolor="#4338CA",
                        standoff=18,
                        startstandoff=18,
                    )
                )

    # 3. Topic nodes grouped by Unit so legend explains unit lanes cleanly
    for u_idx, u_name in enumerate(unit_names):
        color = _UNIT_PALETTE[u_idx % len(_UNIT_PALETTE)]
        xs: List[float] = []
        ys: List[float] = []
        labels: List[str] = []
        hovers: List[str] = []
        border_colors: List[str] = []

        for x, y, _, unit, topic in node_coords:
            if unit.name != u_name:
                continue
            xs.append(x)
            ys.append(y)
            short_name = topic.name if len(topic.name) <= 22 else topic.name[:20] + "…"
            start_tag = "★ " if int(x) == 0 else ""
            labels.append(f"{start_tag}{topic.suggested_learning_order}. {short_name}")
            prereq_txt = (
                ", ".join(p.name for p in topic.prerequisites)
                if topic.prerequisites
                else "None (Recommended starting point)"
            )
            hovers.append(
                f"<b>{topic.suggested_learning_order}. {topic.name}</b><br>"
                f"Unit: {unit.name}<br>"
                f"Est. Difficulty: {topic.difficulty_level}<br>"
                f"Est. Study Time: {topic.estimated_study_minutes} min<br>"
                f"Prerequisites: {prereq_txt}<br>"
                f"Assessment Status: {topic.assessment_status}"
            )
            border_colors.append(_DIFF_BORDER_COLORS.get(topic.difficulty_level, "#475569"))

        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="markers+text",
                name=u_name,
                text=labels,
                textposition="top center",
                textfont=dict(size=11, color="#0F172A"),
                hovertext=hovers,
                hoverinfo="text",
                marker=dict(
                    size=22,
                    color=color,
                    line=dict(width=3, color=border_colors),
                ),
            )
        )

    fig.update_layout(
        title=dict(
            text="Recommended Learning Roadmap (Not Yet Assessed • ★ = Recommended Starting Point)",
            font=dict(size=14, color="#0F172A"),
            x=0.0,
        ),
        annotations=annotations,
        xaxis=dict(
            title="Recommended Learning Sequence",
            tickmode="linear",
            dtick=1,
            showgrid=True,
            gridcolor="#F1F5F9",
            zeroline=False,
            range=[-0.6, max(1.0, len(node_coords) - 0.4)],
        ),
        yaxis=dict(
            tickmode="array",
            tickvals=[unit_to_y[u] for u in unit_names],
            ticktext=[u if len(u) <= 28 else u[:26] + "…" for u in unit_names],
            showgrid=True,
            gridcolor="#F1F5F9",
            zeroline=False,
            range=[-0.7, max(0.7, len(unit_names) - 0.3)],
        ),
        height=max(290, 115 * len(unit_names) + 120),
        margin=dict(l=20, r=20, t=55, b=45),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=-0.28,
            xanchor="left",
            x=0,
        ),
    )
    return fig


def render_curriculum_dashboard(
    student: Dict[str, Any],
    document_service: DocumentService,
    curriculum_service: CurriculumService,
) -> None:
    """Render the Phase 2 AI Curriculum Dashboard with summary metrics, roadmap, and hierarchy."""
    sid = student["id"]

    just_analyzed = st.session_state.pop("just_analyzed_subject", None)
    if just_analyzed:
        st.toast(f"{just_analyzed} curriculum generated!", icon="✨")
        st.success(
            f"AI Curriculum Analysis complete for **{just_analyzed}**! "
            "Explore the learning roadmap, units, topics, and source references below."
        )

    render_guided_pipeline_bar(5)

    doc_stats = document_service.get_student_stats(sid)
    agg = curriculum_service.get_aggregate_curriculum_metrics(sid)
    summaries_by_subject: Dict[str, Dict[str, Any]] = agg["summaries_by_subject"]

    st.markdown(
        f"""
        <div class="em-hero">
            <div class="em-hero-kicker">AI Curriculum Dashboard • {escape_html(student['name'])} ({escape_html(student['grade_level'])})</div>
            <h1>Structured Curriculum & Learning Roadmap</h1>
            <p class="em-hero-meta">
                Curriculum maps generated directly from your uploaded study materials with grounded source citations.
                All topics remain <strong>Not Assessed</strong> until Phase 3 Diagnostic Assessments.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 7 Summary Metric Cards (4 + 3 clean responsive rows)
    pending_total = doc_stats["not_indexed_documents"] + doc_stats["pending_ocr_documents"]
    r1c1, r1c2, r1c3, r1c4 = st.columns(4)
    with r1c1:
        render_metric_card(
            "Study Materials",
            str(doc_stats["total_documents"]),
            "Total uploaded",
            accent="",
        )
    with r1c2:
        render_metric_card(
            "Ready for Learning",
            str(doc_stats["indexed_documents"]),
            "Prepared materials",
            accent="emerald",
        )
    with r1c3:
        render_metric_card(
            "Pending Materials",
            str(pending_total),
            "Waiting or needs attention",
            accent="amber",
        )
    with r1c4:
        render_metric_card(
            "Est. Study Hours",
            f"{agg['estimated_study_hours']}h",
            f"{agg['total_study_minutes']} total min",
            accent="sky",
        )

    st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)

    r2c1, r2c2, r2c3 = st.columns(3)
    with r2c1:
        render_metric_card("Total Units", str(agg["total_units"]), "Across analyzed subjects", accent="violet")
    with r2c2:
        render_metric_card("Total Topics", str(agg["total_topics"]), "Structured concepts", accent="teal")
    with r2c3:
        render_metric_card("Total Subtopics", str(agg["total_subtopics"]), "Detailed breakdown", accent="")

    # Subject Cards
    subjects_all: List[str] = list(student.get("subjects") or [])
    for s in doc_stats["counts_by_subject"]:
        if s not in subjects_all:
            subjects_all.append(s)
    for s in summaries_by_subject:
        if s not in subjects_all:
            subjects_all.append(s)

    st.markdown(
        """
        <div class="em-section-header">
            <div>
                <div class="em-section-title">Subject Curricula</div>
                <div class="em-section-sub">Select a subject to inspect units, topics, formulas, and its learning roadmap</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not subjects_all:
        st.info("No subjects configured yet. Add subjects in Manage Profile to get started.")
        return

    selected_subject: Optional[str] = st.session_state.get("curriculum_selected_subject")
    if selected_subject not in subjects_all:
        # Auto-select the first subject that has a generated curriculum, if any
        ready_subjs = [
            s for s in subjects_all if s in summaries_by_subject
        ]
        selected_subject = ready_subjs[0] if ready_subjs else subjects_all[0]
        st.session_state["curriculum_selected_subject"] = selected_subject

    cols_per_row = 3
    for start in range(0, len(subjects_all), cols_per_row):
        row = subjects_all[start : start + cols_per_row]
        cols = st.columns(cols_per_row)
        for idx, subj in enumerate(row):
            s_info = summaries_by_subject.get(subj)
            status = s_info["status"] if s_info else CURRICULUM_STATUS_NOT_GENERATED
            u_cnt = s_info["unit_count"] if s_info else 0
            t_cnt = s_info["topic_count"] if s_info else 0
            is_selected = subj == selected_subject
            border_style = "border: 2px solid #4338CA;" if is_selected else ""

            with cols[idx]:
                st.markdown(
                    f'<div class="em-subject-card" style="{border_style}">'
                    f'<div style="display:flex;justify-content:space-between;align-items:flex-start;gap:0.4rem;">'
                    f'<div class="em-subject-title">📘 {escape_html(subj)}</div>'
                    f'{render_curriculum_status_badge(status)}'
                    f'</div>'
                    f'<div class="em-subject-count" style="margin-top:0.3rem;">'
                    f'{u_cnt} unit(s) • {t_cnt} topic(s) • {doc_stats["counts_by_subject"].get(subj, 0)} material(s)'
                    f'</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
                if status == CURRICULUM_STATUS_NOT_GENERATED:
                    if st.button(
                        "Analyze Subject →",
                        key=f"curr_card_analyze_{start}_{idx}",
                        use_container_width=True,
                    ):
                        st.session_state["processing_preselect_subject"] = subj
                        st.session_state["current_page"] = "processing"
                        st.rerun()
                else:
                    if st.button(
                        "Viewing Curriculum" if is_selected else "View Curriculum →",
                        type="primary" if is_selected else "secondary",
                        key=f"curr_card_view_{start}_{idx}",
                        use_container_width=True,
                    ):
                        st.session_state["curriculum_selected_subject"] = subj
                        st.rerun()

    st.divider()

    # Detailed Curriculum View for Selected Subject
    curriculum = curriculum_service.get_curriculum(sid, selected_subject)
    if curriculum is None:
        st.info(
            f"No curriculum has been generated for **{selected_subject}** yet. "
            "Index your uploaded study materials and run AI Curriculum Analysis to build it."
        )
        if st.button(
            f"✨ Index & Analyze {selected_subject} →",
            type="primary",
            key="curr_goto_analyze",
        ):
            st.session_state["processing_preselect_subject"] = selected_subject
            st.session_state["current_page"] = "processing"
            st.rerun()
        return

    _render_subject_curriculum_detail(curriculum)

    # Guided Bottom Navigation Bar
    st.divider()
    b1, b2, b3 = st.columns([1, 1.1, 1.3])
    with b1:
        st.button(
            "← Back to Indexing & Analysis",
            use_container_width=True,
            key="curr_back_proc",
            on_click=lambda s=selected_subject: st.session_state.update(
                {"processing_preselect_subject": s, "current_page": "processing"}
            ),
        )
    with b2:
        st.button(
            "✏️ Review & Edit Curriculum",
            type="primary",
            use_container_width=True,
            key="curr_go_review",
            on_click=lambda s=selected_subject: st.session_state.update(
                {
                    "curriculum_selected_subject": s,
                    "current_page": "curriculum_review",
                }
            ),
        )
    with b3:
        st.button(
            "🧭 Start Diagnostic Assessment →",
            type="primary",
            use_container_width=True,
            key="curr_start_diagnostic",
            on_click=lambda s=selected_subject: st.session_state.update(
                {
                    "assessment_preselect_subject": s,
                    "assessment_preselect_mode": "Diagnostic Assessment",
                    "current_page": "assessment_setup",
                }
            ),
        )


def _render_subject_curriculum_detail(curriculum: CurriculumAnalysisModel) -> None:
    """Render selected subject overview, visual roadmap, and collapsible unit/topic hierarchy."""
    header_l, header_r = st.columns([3, 1])
    with header_l:
        st.markdown(f"### 🗺️ {curriculum.subject} Curriculum")
        if curriculum.summary:
            st.markdown(curriculum.summary)
    with header_r:
        st.markdown(
            f"<div style='text-align:right;margin-top:0.4rem;'>"
            f"{render_curriculum_status_badge(curriculum.curriculum_status)}<br/>"
            f"<span style='font-size:0.78rem;color:#64748B;'>Updated {escape_html(format_display_date(curriculum.analyzed_at))}</span>"
            f"</div>",
            unsafe_allow_html=True,
        )

    if curriculum.curriculum_status == CURRICULUM_STATUS_OUTDATED:
        st.warning(
            "🔄 **Update Recommended:** Study materials or student curriculum settings changed since this curriculum was generated. "
            "Use **Back to Indexing & Analysis** to update it (your manual edits will be preserved)."
        )

    if curriculum.curriculum_status == CURRICULUM_STATUS_INSUFFICIENT:
        st.warning(
            "⚠️ **Insufficient Readable Materials:** Upload text-readable PDF, DOCX, or TXT files for this subject to generate full units and topics."
        )

    if curriculum.inconsistencies:
        with st.expander(f"⚠️ Potential Inconsistencies Detected ({len(curriculum.inconsistencies)})", expanded=True):
            for note in curriculum.inconsistencies:
                st.markdown(f"- {note}")

    if curriculum.material_gaps_or_warnings:
        with st.expander(f"ℹ️ Material Coverage Notes ({len(curriculum.material_gaps_or_warnings)})", expanded=False):
            for warn in curriculum.material_gaps_or_warnings:
                st.markdown(f"- {warn}")

    if not curriculum.units:
        return

    # Clear notice distinguishing estimated difficulty from mastery
    st.caption(
        "ℹ️ **Note:** Difficulty badges (**Green** = Beginner, **Orange** = Intermediate, **Red** = Advanced) "
        "reflect estimated topic complexity from your study materials — not actual student performance. "
        "All topics remain **Not Assessed** until Phase 3 Diagnostic Assessments."
    )

    # Visual Learning Roadmap (Plotly + Sequence Strip)
    ordered_topics = sorted(
        [
            (u.name, t)
            for u in curriculum.units
            for t in u.topics
            if not t.outside_exam_syllabus
        ],
        key=lambda pair: pair[1].suggested_learning_order,
    )
    if ordered_topics:
        st.markdown("#### 🧭 Recommended Learning Path")
        strip_parts: List[str] = ['<div class="em-roadmap-strip">']
        for idx, (_, t) in enumerate(ordered_topics):
            strip_parts.append(
                f'<span class="em-roadmap-node">{t.suggested_learning_order}. {escape_html(t.name)}</span>'
            )
            if idx < len(ordered_topics) - 1:
                strip_parts.append('<span class="em-roadmap-arrow">→</span>')
        strip_parts.append("</div>")
        st.markdown("".join(strip_parts), unsafe_allow_html=True)

        fig = _build_learning_roadmap_figure(curriculum)
        if fig is not None:
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    # Collapsible Unit & Topic Hierarchy
    st.markdown("#### 📚 Units & Topics Breakdown")
    show_excluded = st.checkbox(
        "Show topics marked outside exam syllabus",
        value=True,
        key=f"curr_show_excl_{curriculum.student_id}_{curriculum.subject}",
    )

    for u_idx, unit in enumerate(curriculum.units, start=1):
        visible_topics = [
            t for t in unit.topics if show_excluded or not t.outside_exam_syllabus
        ]
        unit_minutes = sum(
            t.estimated_study_minutes for t in visible_topics if not t.outside_exam_syllabus
        )
        expander_title = (
            f"Unit {u_idx}: {unit.name}  —  {len(visible_topics)} topic(s) • ~{unit_minutes} min"
        )
        with st.expander(expander_title, expanded=(u_idx == 1)):
            if unit.description:
                st.markdown(f"*{unit.description}*")
            if not visible_topics:
                st.caption("No visible topics in this unit.")
                continue

            for topic in sorted(visible_topics, key=lambda t: t.suggested_learning_order):
                _render_topic_card(topic, subject=curriculum.subject)


def _render_topic_card(topic: TopicModel, subject: str = "") -> None:
    """Render a detailed topic card with difficulty, LaTeX formulas, prerequisites, and citations."""
    badges_html = (
        f"{render_difficulty_badge(topic.difficulty_level)} "
        f'<span class="em-badge em-badge-neutral">⏱️ ~{topic.estimated_study_minutes} min</span> '
        f'<span class="em-badge em-badge-pending">📋 {escape_html(topic.assessment_status)}</span> '
        f'<span class="em-badge em-badge-neutral">Step #{topic.suggested_learning_order}</span>'
    )
    if topic.is_user_edited:
        badges_html += ' <span class="em-badge em-badge-processed">✓ User Approved</span>'
    if topic.outside_exam_syllabus:
        badges_html += ' <span class="em-badge em-badge-ocr">Outside Exam Syllabus</span>'

    st.markdown(
        f'<div class="em-card" style="margin-bottom:0.75rem;">'
        f'<div class="em-topic-header">'
        f'<div class="em-topic-title">{escape_html(topic.name)}</div>'
        f'<div>{badges_html}</div>'
        f'</div>'
        f'<div style="font-size:0.9rem;color:#334155;">{escape_html(topic.description or "No description provided.")}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    c_left, c_right = st.columns([1.15, 1])

    with c_left:
        if topic.subtopics:
            st.markdown("**Subtopics**")
            for sub in topic.subtopics:
                desc_part = f" — {sub.description}" if sub.description else ""
                st.markdown(f"- **{sub.name}**{desc_part}")

        if topic.learning_objectives:
            st.markdown("**Learning Objectives**")
            for obj in topic.learning_objectives:
                st.markdown(f"- {obj}")

        if topic.key_concepts:
            st.markdown("**Key Concepts**")
            chips = "".join(
                f'<span class="em-chip">{escape_html(c)}</span>'
                for c in topic.key_concepts
            )
            st.markdown(f'<div class="em-chip-row">{chips}</div>', unsafe_allow_html=True)

        if topic.definitions:
            st.markdown("**Key Definitions**")
            for d in topic.definitions:
                st.markdown(f"- **{d.term}:** {d.definition}")

    with c_right:
        if topic.important_formulas:
            st.markdown("**Important Formulas**")
            for formula in topic.important_formulas:
                if formula.description:
                    st.caption(formula.description)
                cleaned = _clean_latex_expr(formula.expression)
                if cleaned:
                    try:
                        st.latex(cleaned)
                    except Exception:
                        st.code(cleaned)

        if topic.prerequisites:
            st.markdown("**Prerequisites**")
            for pr in topic.prerequisites:
                origin_badge = (
                    '<span class="em-badge em-badge-processed">Explicit</span>'
                    if pr.source == "explicit"
                    else '<span class="em-badge em-badge-ocr">AI-Inferred</span>'
                )
                reason_txt = f" — {escape_html(pr.reason)}" if pr.reason else ""
                st.markdown(
                    f"- **{escape_html(pr.name)}** {origin_badge}{reason_txt}",
                    unsafe_allow_html=True,
                )

        if topic.available_practice_materials:
            st.markdown("**Available Practice Materials**")
            for pm in topic.available_practice_materials:
                st.markdown(f"- 📝 {pm}")

        if topic.related_topics:
            st.markdown("**Related Topics**")
            st.caption(", ".join(topic.related_topics))

        if topic.ai_study_recommendation:
            st.info(f"💡 **AI Study Tip (Inferred):** {topic.ai_study_recommendation}")

        if topic.source_references:
            st.markdown("**Grounded Source References**")
            for ref in topic.source_references:
                parts = [f"**{ref.document_name}**"]
                if ref.unit_chapter:
                    parts.append(ref.unit_chapter)
                if ref.page_number is not None:
                    parts.append(f"Page {ref.page_number}")
                if ref.material_type:
                    parts.append(ref.material_type)
                note = f" — *{ref.excerpt_note}*" if ref.excerpt_note else ""
                st.markdown(f"- 📄 {' • '.join(parts)}{note}")
        else:
            st.caption("Source references: Manually added or no page citation recorded.")

    if subject and not topic.outside_exam_syllabus:
        st.button(
            f"🎓 Learn '{topic.name}' with AI Tutor →",
            key=f"curr_learn_topic_{subject}_{topic.topic_id}",
            on_click=lambda s=subject, tid=topic.topic_id: st.session_state.update(
                {
                    "active_tutor_session_id": None,
                    "tutor_launch_subject": s,
                    "tutor_launch_topic_id": tid,
                    "current_page": "tutor_workspace",
                }
            ),
        )

    st.markdown("<div style='height:0.25rem;'></div>", unsafe_allow_html=True)
