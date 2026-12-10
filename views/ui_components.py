"""Reusable Streamlit UI components and formatting helpers for EduMind AI."""

from __future__ import annotations

import html
from datetime import datetime
from typing import Any, Dict, List, Optional

import streamlit as st

from config import (
    ASSETS_DIR,
    CURRICULUM_STATUS_FAILED,
    CURRICULUM_STATUS_IN_PROGRESS,
    CURRICULUM_STATUS_INSUFFICIENT,
    CURRICULUM_STATUS_LABELS,
    CURRICULUM_STATUS_NOT_GENERATED,
    CURRICULUM_STATUS_OUTDATED,
    CURRICULUM_STATUS_READY,
    DEFAULT_SUBJECTS,
    INDEX_STATUS_FAILED,
    INDEX_STATUS_INDEXED,
    INDEX_STATUS_INDEXING,
    INDEX_STATUS_LABELS,
    INDEX_STATUS_NOT_INDEXED,
    INDEX_STATUS_PENDING_OCR,
    MATERIAL_TYPES,
    MAX_UPLOAD_SIZE_MB,
    STATUS_FAILED,
    STATUS_LABELS,
    STATUS_PENDING,
    STATUS_PENDING_OCR,
    STATUS_PROCESSED,
    SUPPORTED_UPLOAD_TYPES,
)
from services.document_processor import DocumentProcessor
from services.document_service import (
    DocumentProcessingError,
    DocumentService,
    DocumentValidationError,
    DuplicateDocumentError,
)
from services.student_service import ServiceError, StudentService
from utils.file_utils import format_file_size

ONBOARDING_STEPS: List[str] = [
    "Student Profile",
    "Preferences",
    "Study Materials",
    "Review Setup",
    "Complete",
]


def inject_custom_css() -> None:
    """Load and inject EduMind AI stylesheet."""
    css_path = ASSETS_DIR / "styles.css"
    if css_path.exists():
        css_text = css_path.read_text(encoding="utf-8")
        st.markdown(f"<style>{css_text}</style>", unsafe_allow_html=True)


def escape_html(value: Any) -> str:
    """Safely escape user-supplied text before rendering inside HTML templates."""
    return html.escape(str(value if value is not None else ""))


def format_display_date(iso_timestamp: str) -> str:
    """Format an ISO-8601 timestamp into a readable date string."""
    if not iso_timestamp:
        return "—"
    try:
        cleaned = iso_timestamp.replace("Z", "+00:00")
        dt = datetime.fromisoformat(cleaned)
        return dt.strftime("%b %d, %Y")
    except ValueError:
        return iso_timestamp[:10]


LEARNING_READINESS_STATUSES: List[str] = [
    "Ready for Learning",
    "Processing Material",
    "Processing Failed",
    "Needs Attention",
]


def get_learning_readiness_status(doc: Dict[str, Any]) -> str:
    """Map internal extraction/indexing state to a student-friendly learning readiness label."""
    proc = str(doc.get("processing_status") or "")
    idx = str(doc.get("indexing_status") or "")

    if proc == STATUS_FAILED or idx == INDEX_STATUS_FAILED:
        return "Processing Failed"
    if doc.get("requires_ocr") or proc == STATUS_PENDING_OCR or idx == INDEX_STATUS_PENDING_OCR:
        return "Needs Attention"
    if proc == STATUS_PENDING or idx == INDEX_STATUS_INDEXING:
        return "Processing Material"
    return "Ready for Learning"


def render_learning_readiness_badge(doc: Dict[str, Any]) -> str:
    """Return a single-line HTML status pill using student-friendly learning readiness labels."""
    label = get_learning_readiness_status(doc)
    css_class = {
        "Ready for Learning": "em-badge-processed",
        "Processing Material": "em-badge-pending",
        "Processing Failed": "em-badge-failed",
        "Needs Attention": "em-badge-ocr",
    }.get(label, "em-badge-neutral")
    return f'<span class="em-badge {css_class}">{escape_html(label)}</span>'


def is_document_ready_for_learning(doc: Dict[str, Any]) -> bool:
    """Return True when a document has readable content eligible for curriculum analysis."""
    return get_learning_readiness_status(doc) == "Ready for Learning"


def render_status_badge(status: str) -> str:
    """Return an HTML badge pill for a document processing status."""
    label = escape_html(STATUS_LABELS.get(status, status.replace("_", " ").title()))
    css_class = {
        STATUS_PROCESSED: "em-badge-processed",
        STATUS_PENDING_OCR: "em-badge-ocr",
        STATUS_PENDING: "em-badge-pending",
        STATUS_FAILED: "em-badge-failed",
    }.get(status, "em-badge-pending")
    return f'<span class="em-badge {css_class}">{label}</span>'


def render_indexing_badge(status: str) -> str:
    """Return an HTML badge pill for document vector indexing status."""
    label = escape_html(INDEX_STATUS_LABELS.get(status, status.replace("_", " ").title()))
    css_class = {
        INDEX_STATUS_INDEXED: "em-badge-processed",
        INDEX_STATUS_INDEXING: "em-badge-pending",
        INDEX_STATUS_PENDING_OCR: "em-badge-ocr",
        INDEX_STATUS_NOT_INDEXED: "em-badge-neutral",
        INDEX_STATUS_FAILED: "em-badge-failed",
    }.get(status, "em-badge-neutral")
    return f'<span class="em-badge {css_class}">{label}</span>'


def render_curriculum_status_badge(status: str) -> str:
    """Return an HTML badge pill for AI curriculum analysis status."""
    label = escape_html(
        CURRICULUM_STATUS_LABELS.get(status, status.replace("_", " ").title())
    )
    css_class = {
        CURRICULUM_STATUS_READY: "em-badge-processed",
        CURRICULUM_STATUS_OUTDATED: "em-badge-ocr",
        CURRICULUM_STATUS_IN_PROGRESS: "em-badge-pending",
        CURRICULUM_STATUS_INSUFFICIENT: "em-badge-ocr",
        CURRICULUM_STATUS_NOT_GENERATED: "em-badge-neutral",
        CURRICULUM_STATUS_FAILED: "em-badge-failed",
    }.get(status, "em-badge-neutral")
    return f'<span class="em-badge {css_class}">{label}</span>'


def render_difficulty_badge(difficulty: str) -> str:
    """Return color-coded difficulty badge: Green (Beginner), Orange (Intermediate), Red (Advanced)."""
    clean = str(difficulty or "Intermediate").strip()
    css_class = {
        "Beginner": "em-diff-beginner",
        "Intermediate": "em-diff-intermediate",
        "Advanced": "em-diff-advanced",
    }.get(clean, "em-diff-intermediate")
    return f'<span class="em-badge {css_class}">Est. {escape_html(clean)}</span>'


GUIDED_PIPELINE_STEPS: List[str] = [
    "Student Profile",
    "Upload Materials",
    "Index Materials",
    "Analyze Curriculum",
    "Review Curriculum",
    "Diagnostic Assessment",
]


def render_guided_pipeline_bar(current_stage: int) -> None:
    """Render the 6-stage Phase 2 guided learning pipeline stepper."""
    parts: List[str] = ['<div class="em-stepper">']
    for idx, label in enumerate(GUIDED_PIPELINE_STEPS, start=1):
        if idx < current_stage:
            step_cls = "em-step em-step-done"
            icon = "✓"
        elif idx == current_stage:
            step_cls = "em-step em-step-active"
            icon = str(idx)
        else:
            step_cls = "em-step"
            icon = str(idx)

        parts.append(
            f'<div class="{step_cls}">'
            f'<div class="em-step-circle">{icon}</div>'
            f'<div class="em-step-label">{escape_html(label)}</div>'
            f"</div>"
        )
        if idx < len(GUIDED_PIPELINE_STEPS):
            line_cls = "em-step-line done" if idx < current_stage else "em-step-line"
            parts.append(f'<div class="{line_cls}"></div>')

    parts.append("</div>")
    st.markdown("".join(parts), unsafe_allow_html=True)


def render_ai_consent_panel(
    student: Dict[str, Any],
    student_service: StudentService,
    key_prefix: str,
) -> bool:
    """Render explicit parent/authorized-user consent notice before sending academic excerpts to AI providers."""
    if student.get("ai_consent_granted"):
        st.markdown(
            '<div class="em-privacy-note">✅ <strong>AI Analysis Consent Active:</strong> '
            "Embeddings, local OCR, vector search, and math validation run locally on this device. "
            "Only academic study material excerpts, subject, and grade level (never student name or school) "
            "are sent to your configured AI provider (Groq or OpenAI) when you click Generate.</div>",
            unsafe_allow_html=True,
        )
        return True

    st.markdown(
        '<div class="em-consent-box">'
        '<strong>🛡️ Parent / Authorized User Consent Required for External AI Features</strong><br/>'
        '<ul style="margin:0.4rem 0 0.25rem 1.1rem; padding:0;">'
        '<li><strong>Local Processing:</strong> Document extraction, local OCR, embeddings, vector storage, and mathematical grading run <strong>100% locally</strong> on this device.</li>'
        '<li><strong>External AI Provider:</strong> When you explicitly run Curriculum Analysis or generate new questions, relevant academic excerpts, subject name, and grade level are sent to your configured provider (<strong>Groq</strong> or <strong>OpenAI</strong>).</li>'
        '<li><strong>Privacy Minimization:</strong> Student names, school names, and unnecessary personal details are <strong>never</strong> sent to external AI providers.</li>'
        '<li><em>Note:</em> Formal third-party children\'s privacy compliance review has not been performed; please ensure authorized adult supervision before enabling external AI processing.</li>'
        '</ul>'
        '</div>',
        unsafe_allow_html=True,
    )

    agree = st.checkbox(
        "I am a parent or authorized user and consent to sending academic study material excerpts to the configured AI provider (Groq or OpenAI).",
        key=f"{key_prefix}_consent_chk_{student['id']}",
    )
    if st.button(
        "Grant Consent & Enable AI Features",
        type="primary",
        disabled=not agree,
        key=f"{key_prefix}_consent_btn_{student['id']}",
    ):
        student_service.set_ai_consent(student["id"], granted=True)
        st.toast("Consent recorded. AI features are now enabled.", icon="✅")
        st.rerun()

    return False


def render_stepper(current_step: int) -> None:
    """Render the 5-step horizontal onboarding progress indicator."""
    parts: List[str] = ['<div class="em-stepper">']
    for idx, label in enumerate(ONBOARDING_STEPS, start=1):
        if idx < current_step:
            step_cls = "em-step em-step-done"
            icon = "✓"
        elif idx == current_step:
            step_cls = "em-step em-step-active"
            icon = str(idx)
        else:
            step_cls = "em-step"
            icon = str(idx)

        parts.append(
            f'<div class="{step_cls}">'
            f'<div class="em-step-circle">{icon}</div>'
            f'<div class="em-step-label">{escape_html(label)}</div>'
            f"</div>"
        )
        if idx < len(ONBOARDING_STEPS):
            line_cls = "em-step-line done" if idx < current_step else "em-step-line"
            parts.append(f'<div class="{line_cls}"></div>')

    parts.append("</div>")
    st.markdown("".join(parts), unsafe_allow_html=True)


def render_metric_card(
    label: str, value: str, subtitle: str = "", accent: str = ""
) -> None:
    """Render a styled dashboard metric summary card with single-line HTML (zero Markdown indent issues)."""
    cls = f"em-metric-card {accent}".strip()
    sub_html = f'<div class="em-metric-sub">{escape_html(subtitle)}</div>' if subtitle else ""
    st.markdown(
        f'<div class="{cls}">'
        f'<div class="em-metric-label">{escape_html(label)}</div>'
        f'<div class="em-metric-value">{escape_html(value)}</div>'
        f"{sub_html}"
        f"</div>",
        unsafe_allow_html=True,
    )


def render_chip_list(items: List[str], variant: str = "") -> None:
    """Render a horizontal wrap of styled chips."""
    if not items:
        st.caption("None configured yet.")
        return
    cls = "em-chip em-chip-teal" if variant == "teal" else "em-chip"
    chips = "".join(f'<span class="{cls}">{escape_html(item)}</span>' for item in items)
    st.markdown(f'<div class="em-chip-row">{chips}</div>', unsafe_allow_html=True)


def render_document_preview(doc: Dict[str, Any], key_prefix: str) -> None:
    """Render a user-friendly preview of extracted document text or OCR notice."""
    status = doc.get("processing_status", "")
    pages: List[Dict[str, Any]] = doc.get("extracted_pages") or []
    full_text: str = doc.get("extracted_text") or ""

    if status == STATUS_PENDING_OCR or doc.get("requires_ocr"):
        st.info(
            "🔍 **No OCR Text Detected:** This file is a scan or image from which no readable "
            "text was extracted yet. You can retry with **Run OCR** in the library or upload a clearer copy."
        )
        return

    if not full_text.strip():
        st.warning(
            doc.get("status_message")
            or "No extracted text preview is available for this document."
        )
        return

    if len(pages) > 1:
        view_options = ["Summary Preview"] + [f"Page {p['page']}" for p in pages]
        selected_view = st.selectbox(
            "Select page to inspect",
            options=view_options,
            key=f"{key_prefix}_page_select_{doc['id']}",
        )
        if selected_view == "Summary Preview":
            preview_text, truncated = DocumentProcessor.build_preview(full_text)
            st.markdown(
                f'<div class="em-preview-box">{escape_html(preview_text)}</div>',
                unsafe_allow_html=True,
            )
            if truncated:
                st.caption(
                    f"Showing preview of {len(pages)} extracted pages. "
                    "Choose a specific page above to inspect full page content."
                )
        else:
            page_num = int(selected_view.replace("Page ", ""))
            matched = next((p for p in pages if p["page"] == page_num), None)
            page_text = (matched or {}).get("text", "") or "(Blank page)"
            st.markdown(
                f'<div class="em-preview-box">{escape_html(page_text)}</div>',
                unsafe_allow_html=True,
            )
    else:
        preview_text, truncated = DocumentProcessor.build_preview(full_text, max_chars=2400)
        st.markdown(
            f'<div class="em-preview-box">{escape_html(preview_text)}</div>',
            unsafe_allow_html=True,
        )
        if truncated:
            with st.expander("Show full extracted text"):
                st.text(full_text)


def render_upload_widget(
    student: Dict[str, Any],
    document_service: DocumentService,
    student_service: StudentService,
    key_prefix: str,
    default_subject: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Reusable multi-file upload component with metadata, progress bar, and extraction feedback."""
    student_subjects: List[str] = list(student.get("subjects") or [])
    subject_options = student_subjects if student_subjects else list(DEFAULT_SUBJECTS)

    # Ensure default_subject is selectable
    if default_subject and default_subject in subject_options:
        default_idx = subject_options.index(default_subject)
    else:
        default_idx = 0

    col_meta1, col_meta2, col_meta3 = st.columns([1.2, 1.2, 1.1])
    with col_meta1:
        selected_subject = st.selectbox(
            "Subject *",
            options=subject_options + ["+ Add new subject..."],
            index=default_idx,
            key=f"{key_prefix}_subject_select",
        )
    with col_meta2:
        unit_chapter = st.text_input(
            "Unit or Chapter",
            placeholder="e.g., Unit 3: Quadratic Equations",
            key=f"{key_prefix}_unit_input",
        )
    with col_meta3:
        material_type = st.selectbox(
            "Material Type *",
            options=MATERIAL_TYPES,
            key=f"{key_prefix}_type_select",
        )

    custom_subject = ""
    if selected_subject == "+ Add new subject...":
        custom_subject = st.text_input(
            "Enter New Subject Name *",
            placeholder="e.g., AP Calculus AB",
            key=f"{key_prefix}_custom_subject",
        )

    description = st.text_input(
        "Description (optional)",
        placeholder="Brief note about what this document covers...",
        key=f"{key_prefix}_desc_input",
    )

    uploader_counter_key = f"{key_prefix}_uploader_nonce"
    if uploader_counter_key not in st.session_state:
        st.session_state[uploader_counter_key] = 0

    uploaded_files = st.file_uploader(
        f"Select one or more study files (Max {MAX_UPLOAD_SIZE_MB} MB each)",
        type=SUPPORTED_UPLOAD_TYPES,
        accept_multiple_files=True,
        key=f"{key_prefix}_files_{st.session_state[uploader_counter_key]}",
        help="Supported formats: PDF, DOCX, TXT, PNG, JPG, JPEG. Text is extracted locally.",
    )

    newly_uploaded: List[Dict[str, Any]] = []

    if uploaded_files:
        st.caption(f"{len(uploaded_files)} file(s) selected and ready to add.")

    upload_clicked = st.button(
        "Add Study Materials",
        type="primary",
        disabled=not uploaded_files,
        key=f"{key_prefix}_upload_btn",
        use_container_width=False,
    )

    # Display flash notifications from just-completed upload rerun
    flash_key = f"{key_prefix}_upload_flash"
    flash_data = st.session_state.pop(flash_key, None)
    if isinstance(flash_data, dict):
        if flash_data.get("success_count", 0) > 0:
            st.success(
                f"Added {flash_data['success_count']} study material(s) — ready for learning!"
            )
        if flash_data.get("ocr_count", 0) > 0:
            st.info(
                f"Saved {flash_data['ocr_count']} file(s) marked **Needs Attention** "
                "because no clear readable text was detected."
            )
        for err in flash_data.get("errors") or []:
            st.error(err)

    if upload_clicked and uploaded_files:
        final_subject = (
            custom_subject.strip()
            if selected_subject == "+ Add new subject..."
            else selected_subject
        )

        if not final_subject:
            st.error("Please enter a subject name before uploading.")
            return []

        # Automatically add new custom subject to student's profile if needed
        if final_subject not in student_subjects:
            try:
                student_service.add_subject(student["id"], final_subject)
            except ServiceError:
                pass

        progress_bar = st.progress(0.0, text="Preparing study materials...")
        success_count = 0
        ocr_count = 0
        errors: List[str] = []

        total = len(uploaded_files)
        for idx, file_obj in enumerate(uploaded_files, start=1):
            progress_bar.progress(
                (idx - 0.5) / total,
                text=f"Preparing ({idx}/{total}): {file_obj.name}...",
            )
            try:
                raw_bytes = file_obj.getvalue()
                created = document_service.upload_document(
                    student_id=student["id"],
                    filename=file_obj.name,
                    file_bytes=raw_bytes,
                    subject=final_subject,
                    material_type=material_type,
                    unit_chapter=unit_chapter,
                    description=description,
                )
                newly_uploaded.append(created)
                if created.get("processing_status") == STATUS_PENDING_OCR:
                    ocr_count += 1
                else:
                    success_count += 1
            except DuplicateDocumentError as exc:
                errors.append(f"⚠️ **{file_obj.name}:** {exc}")
            except (DocumentValidationError, DocumentProcessingError, ServiceError) as exc:
                errors.append(f"❌ **{file_obj.name}:** {exc}")
            except Exception:
                errors.append(
                    f"❌ **{file_obj.name}:** An unexpected error occurred while processing this file."
                )

            progress_bar.progress(idx / total, text=f"Completed {idx}/{total} file(s).")

        progress_bar.empty()

        if newly_uploaded:
            st.session_state[uploader_counter_key] += 1
            st.session_state[flash_key] = {
                "success_count": success_count,
                "ocr_count": ocr_count,
                "errors": errors,
            }
            st.rerun()
        else:
            for err in errors:
                st.error(err)

    return newly_uploaded
