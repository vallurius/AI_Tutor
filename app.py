"""EduMind AI — Phase 1, Phase 2 & Phase 3 Streamlit Application Entrypoint."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import streamlit as st

import config
from config import APP_NAME, APP_TAGLINE, ensure_directories
from database.db_manager import DatabaseManager
from services.answer_evaluator import AnswerEvaluator
from services.assessment_service import AssessmentService
from services.chunking_service import ChunkingService
from services.curriculum_service import CurriculumService
from services.document_processor import DocumentProcessor
from services.document_service import DocumentService
from services.embedding_service import EmbeddingService
from services.graph_service import GraphService
from services.indexing_service import IndexingService
from services.learning_evidence_service import LearningEvidenceService
from services.lesson_service import LessonService
from services.llm_service import LLMService, _sanitize_error_text
from services.mastery_service import MasteryService
from services.math_evaluator import MathEvaluator
from services.mistake_analysis_service import MistakeAnalysisService
from services.question_generator import QuestionGenerator
from services.question_validator import QuestionValidator
from services.recommendation_service import RecommendationService
from services.retrieval_service import RetrievalService
from services.session_memory_service import SessionMemoryService
from services.student_service import StudentService
from services.teaching_strategy_service import TeachingStrategyService
from services.tutor_orchestrator import TutorOrchestrator
from services.tutor_service import TutorService
from services.vector_store_service import VectorStoreService
from services.visualization_service import VisualizationService
from views.assessment_history import render_assessment_history
from views.assessment_results import render_assessment_results
from views.assessment_session import render_assessment_session
from views.assessment_setup import render_assessment_setup
from views.curriculum_dashboard import render_curriculum_dashboard
from views.curriculum_review import render_curriculum_review
from views.dashboard import render_dashboard
from views.developer_tools import render_developer_tools
from views.lesson_summary import render_lesson_summary
from views.material_library import render_material_library
from views.mistake_review import render_mistake_review
from views.onboarding import render_onboarding
from views.processing_status import render_processing_status
from views.student_profile import render_student_profile
from views.tutor_workspace import render_tutor_workspace
from views.ui_components import escape_html, inject_custom_css
from views.upload_materials import render_upload_materials

st.set_page_config(
    page_title=f"{APP_NAME} — Adaptive Learning Tutor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)


_LOGGER = logging.getLogger(__name__)
_SERVICES_CACHE_VERSION = "4.0-interactive-tutor"

_USER_SAFE_ERROR_NAMES = {
    "ServiceError",
    "ValidationError",
    "NotFoundError",
    "CurriculumConsentError",
    "LLMServiceError",
    "LLMConfigurationError",
    "LLMAuthenticationError",
    "LLMModelNotFoundError",
    "LLMRateLimitError",
    "LLMSpendLimitExceededError",
    "LLMInvalidResponseError",
    "DuplicateSubmissionError",
    "DocumentValidationError",
    "DuplicateDocumentError",
    "DocumentProcessingError",
    "DocumentAccessError",
}


def _is_user_safe_error(exc: Exception) -> bool:
    """Match expected service/LLM exceptions even across Streamlit hot-reload module identity shifts."""
    return any(cls.__name__ in _USER_SAFE_ERROR_NAMES for cls in type(exc).__mro__)


@st.cache_resource
def _init_services(
    db_path: str,
    upload_dir: str,
    extracted_dir: str,
    vector_db_path: str,
    cache_version: str = _SERVICES_CACHE_VERSION,
) -> Dict[str, Any]:
    """Initialize local storage, SQLite DB, ChromaDB vector store, and all Phase 1–3 services."""
    db_p = Path(db_path)
    up_p = Path(upload_dir)
    ex_p = Path(extracted_dir)
    vec_p = Path(vector_db_path)

    ensure_directories(db_p, up_p, ex_p, vec_p)
    db_manager = DatabaseManager(db_p)
    vector_store = VectorStoreService(
        persist_directory=vec_p,
        embedding_model=config.EMBEDDING_MODEL,
        indexing_version=config.INDEXING_VERSION,
    )
    chunking_service = ChunkingService(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
    )
    embedding_service = EmbeddingService(
        model_name=config.EMBEDDING_MODEL,
        batch_size=config.EMBEDDING_BATCH_SIZE,
    )
    indexing_service = IndexingService(
        db_manager=db_manager,
        chunking_service=chunking_service,
        embedding_service=embedding_service,
        vector_store=vector_store,
        indexing_version=config.INDEXING_VERSION,
    )
    retrieval_service = RetrievalService(
        embedding_service=embedding_service,
        vector_store=vector_store,
    )
    llm_service = LLMService(
        db_manager=db_manager,
        temperature=config.GROQ_TEMPERATURE,
        timeout_seconds=config.GROQ_TIMEOUT_SECONDS,
        max_retries=config.GROQ_MAX_RETRIES,
    )
    curriculum_service = CurriculumService(
        db_manager=db_manager,
        llm_service=llm_service,
        analysis_version=config.CURRICULUM_ANALYSIS_VERSION,
        max_chars_per_batch=config.GROQ_MAX_INPUT_CHARS_PER_BATCH,
        max_requests_per_analysis=config.GROQ_MAX_REQUESTS_PER_ANALYSIS,
    )
    student_service = StudentService(
        db_manager=db_manager,
        upload_dir=up_p,
        extracted_dir=ex_p,
        vector_store=vector_store,
    )
    processor = DocumentProcessor()
    document_service = DocumentService(
        db_manager=db_manager,
        processor=processor,
        upload_dir=up_p,
        extracted_dir=ex_p,
        vector_store=vector_store,
    )

    # Phase 3: Assessment, Math, Graph, Mastery & Recommendation Services
    math_evaluator = MathEvaluator(tolerance=config.NUMERICAL_TOLERANCE)
    graph_service = GraphService(math_evaluator=math_evaluator)
    question_validator = QuestionValidator(
        math_evaluator=math_evaluator,
        graph_service=graph_service,
    )
    question_generator = QuestionGenerator(
        db_manager=db_manager,
        llm_service=llm_service,
        retrieval_service=retrieval_service,
        validator=question_validator,
        batch_size=config.QUESTION_BATCH_SIZE,
    )
    answer_evaluator = AnswerEvaluator(
        math_evaluator=math_evaluator,
        llm_service=llm_service,
    )
    mistake_service = MistakeAnalysisService(llm_service=llm_service)
    mastery_service = MasteryService(
        min_questions_for_classification=config.MASTERY_MIN_QUESTIONS
    )
    recommendation_service = RecommendationService()
    assessment_service = AssessmentService(
        db_manager=db_manager,
        question_generator=question_generator,
        answer_evaluator=answer_evaluator,
        mistake_service=mistake_service,
        mastery_service=mastery_service,
        recommendation_service=recommendation_service,
    )

    # Phase 4: Interactive AI Tutor, Visual Math, Strategy, Session Memory & Orchestrator
    visualization_service = VisualizationService(
        math_evaluator=math_evaluator,
        graph_service=graph_service,
    )
    strategy_service = TeachingStrategyService()
    session_memory = SessionMemoryService(db_manager=db_manager)
    learning_evidence = LearningEvidenceService(db_manager=db_manager)
    tutor_service = TutorService(
        db_manager=db_manager,
        llm_service=llm_service,
        retrieval_service=retrieval_service,
        visualization_service=visualization_service,
        strategy_service=strategy_service,
    )
    lesson_service = LessonService(
        db_manager=db_manager,
        curriculum_service=curriculum_service,
        memory_service=session_memory,
    )
    tutor_orchestrator = TutorOrchestrator(
        db_manager=db_manager,
        lesson_service=lesson_service,
        tutor_service=tutor_service,
        memory_service=session_memory,
        evidence_service=learning_evidence,
        strategy_service=strategy_service,
        visualization_service=visualization_service,
        answer_evaluator=answer_evaluator,
        question_generator=question_generator,
    )

    return {
        "db": db_manager,
        "vector_store": vector_store,
        "chunking": chunking_service,
        "embedding": embedding_service,
        "indexing": indexing_service,
        "retrieval": retrieval_service,
        "llm": llm_service,
        "curriculum": curriculum_service,
        "student": student_service,
        "document": document_service,
        "graph": graph_service,
        "assessment": assessment_service,
        "visualization": visualization_service,
        "lesson": lesson_service,
        "tutor_orchestrator": tutor_orchestrator,
    }


def _render_sidebar(
    all_students: List[Dict[str, Any]],
    active_student: Optional[Dict[str, Any]],
) -> None:
    """Render branded navigation sidebar with multi-student switcher and collapsible dev tools."""
    with st.sidebar:
        st.markdown(
            f'<div class="em-brand-box">'
            f'<div class="em-brand-title">🎓 {escape_html(APP_NAME)}</div>'
            f'<div class="em-brand-sub">{escape_html(APP_TAGLINE)}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        if all_students:
            st.markdown("##### Saved Student Profiles")
            student_map = {s["id"]: s for s in all_students}
            option_ids = [s["id"] for s in all_students]

            current_active_id = active_student["id"] if active_student else None
            select_options: List[Optional[int]] = (
                option_ids if current_active_id in student_map else [None] + option_ids
            )
            current_index = (
                select_options.index(current_active_id)
                if current_active_id in select_options
                else 0
            )

            def _format_student_option(sid: Optional[int]) -> str:
                if sid is None:
                    return "— Select a student —"
                s = student_map[sid]
                suffix = "" if s["onboarding_completed"] else " • Setup in progress"
                return f"{s['name']} ({s['grade_level']}{suffix})"

            chosen_id = st.selectbox(
                "Switch student profile",
                options=select_options,
                index=current_index,
                format_func=_format_student_option,
                label_visibility="collapsed",
                key="sidebar_student_switcher",
            )

            if chosen_id is not None and chosen_id != current_active_id:
                chosen_student = student_map[chosen_id]
                st.session_state["active_student_id"] = chosen_id
                st.query_params["student_id"] = str(chosen_id)
                for stale_key in (
                    "curriculum_selected_subject",
                    "active_assessment_id",
                    "results_assessment_id",
                    "review_assessment_id",
                ):
                    st.session_state.pop(stale_key, None)
                if chosen_student["onboarding_completed"]:
                    st.session_state["current_page"] = "dashboard"
                    st.session_state.pop("onboarding_student_id", None)
                    st.session_state.pop("onboarding_step", None)
                else:
                    st.session_state["current_page"] = "onboarding"
                    st.session_state["onboarding_student_id"] = chosen_id
                    st.session_state["onboarding_step"] = (
                        3 if chosen_student.get("subjects") else 2
                    )
                st.rerun()

        current_page = st.session_state.get("current_page", "onboarding")

        if active_student is not None:
            st.markdown("##### Learning Workspace")
            nav_items = [
                ("dashboard", "🏠 Dashboard"),
                ("tutor_workspace", "🎓 Continue Learning"),
                ("assessment_setup", "🧭 Take Assessment"),
                ("mistake_review", "🔍 Review Mistakes"),
                ("assessment_history", "📊 My Progress"),
                ("curriculum_dashboard", "🗺️ Curriculum Roadmap"),
                ("library", "📚 Study Materials"),
                ("upload", "📤 Upload Materials"),
                ("processing", "⚡ Curriculum Analysis"),
                ("curriculum_review", "✏️ Edit Curriculum"),
                ("profile", "👤 Manage Profile"),
            ]
            for page_key, label in nav_items:
                btn_type = "primary" if current_page == page_key else "secondary"
                st.button(
                    label,
                    type=btn_type,
                    use_container_width=True,
                    key=f"side_nav_{page_key}",
                    on_click=lambda p=page_key: st.session_state.update(
                        {"current_page": p}
                    ),
                )

        st.divider()

        if st.button(
            "➕ Add New Student",
            use_container_width=True,
            key="side_add_student",
        ):
            st.session_state["current_page"] = "onboarding"
            st.session_state["onboarding_step"] = 1
            st.session_state.pop("onboarding_student_id", None)
            st.rerun()

        st.markdown("")
        with st.expander("🛠️ Developer Tools", expanded=False):
            st.caption("Internal RAG, OCR & Assessment diagnostics.")
            st.button(
                "Open Developer Diagnostics",
                use_container_width=True,
                key="side_nav_dev_rag",
                on_click=lambda: st.session_state.update(
                    {"current_page": "developer_tools"}
                ),
            )

        st.caption(
            "🔒 **Local Storage • Consent-Gated AI**\n\n"
            "Student profiles, materials, OCR, and embeddings stay local."
        )


def main() -> None:
    """Run the EduMind AI Streamlit application."""
    inject_custom_css()
    services = _init_services(
        str(config.DATABASE_PATH),
        str(config.UPLOAD_DIR),
        str(config.EXTRACTED_DIR),
        str(config.VECTOR_DB_PATH),
        cache_version=_SERVICES_CACHE_VERSION,
    )
    student_service: StudentService = services["student"]
    document_service: DocumentService = services["document"]
    indexing_service: IndexingService = services["indexing"]
    retrieval_service: RetrievalService = services["retrieval"]
    curriculum_service: CurriculumService = services["curriculum"]
    vector_store: VectorStoreService = services["vector_store"]
    llm_service: LLMService = services["llm"]
    graph_service: GraphService = services["graph"]
    assessment_service: AssessmentService = services["assessment"]
    lesson_service: LessonService = services["lesson"]
    tutor_orchestrator: TutorOrchestrator = services["tutor_orchestrator"]

    all_students = student_service.list_students()

    # Restore active student across browser refreshes via URL query parameter
    if st.session_state.get("active_student_id") is None:
        qp_sid = st.query_params.get("student_id")
        if qp_sid:
            try:
                restored = student_service.get_student(int(qp_sid))
                if restored is not None:
                    st.session_state["active_student_id"] = restored["id"]
                    if restored["onboarding_completed"]:
                        st.session_state["current_page"] = "dashboard"
                    else:
                        st.session_state["current_page"] = "onboarding"
                        st.session_state["onboarding_student_id"] = restored["id"]
                        st.session_state["onboarding_step"] = (
                            3 if restored.get("subjects") else 2
                        )
            except (TypeError, ValueError):
                pass

    active_student_id = st.session_state.get("active_student_id")
    active_student: Optional[Dict[str, Any]] = (
        student_service.get_student(int(active_student_id))
        if active_student_id is not None
        else None
    )

    if active_student is None and active_student_id is not None:
        st.session_state.pop("active_student_id", None)
        st.query_params.pop("student_id", None)
    elif active_student is not None:
        st.query_params["student_id"] = str(active_student["id"])

    if "current_page" not in st.session_state:
        st.session_state["current_page"] = "onboarding"

    current_page: str = st.session_state["current_page"]

    if current_page not in ("onboarding", "developer_tools") and active_student is None:
        current_page = "onboarding"
        st.session_state["current_page"] = "onboarding"

    _render_sidebar(all_students, active_student)

    try:
        if current_page == "onboarding":
            render_onboarding(
                student_service=student_service,
                document_service=document_service,
            )
        elif current_page == "dashboard" and active_student is not None:
            render_dashboard(
                student=active_student,
                document_service=document_service,
                curriculum_service=curriculum_service,
                lesson_service=lesson_service,
            )
        elif current_page == "tutor_workspace" and active_student is not None:
            render_tutor_workspace(
                student=active_student,
                student_service=student_service,
                orchestrator=tutor_orchestrator,
            )
        elif current_page == "lesson_summary" and active_student is not None:
            render_lesson_summary(
                student=active_student,
                orchestrator=tutor_orchestrator,
            )
        elif current_page == "profile" and active_student is not None:
            render_student_profile(
                student=active_student,
                student_service=student_service,
                document_service=document_service,
            )
        elif current_page == "upload" and active_student is not None:
            render_upload_materials(
                student=active_student,
                document_service=document_service,
                student_service=student_service,
            )
        elif current_page == "processing" and active_student is not None:
            render_processing_status(
                student=active_student,
                student_service=student_service,
                document_service=document_service,
                indexing_service=indexing_service,
                curriculum_service=curriculum_service,
            )
        elif current_page == "curriculum_dashboard" and active_student is not None:
            render_curriculum_dashboard(
                student=active_student,
                document_service=document_service,
                curriculum_service=curriculum_service,
            )
        elif current_page == "curriculum_review" and active_student is not None:
            render_curriculum_review(
                student=active_student,
                student_service=student_service,
                curriculum_service=curriculum_service,
            )
        elif current_page == "library" and active_student is not None:
            render_material_library(
                student=active_student,
                document_service=document_service,
            )
        elif current_page == "assessment_setup" and active_student is not None:
            render_assessment_setup(
                student=active_student,
                student_service=student_service,
                curriculum_service=curriculum_service,
                assessment_service=assessment_service,
            )
        elif current_page == "assessment_session" and active_student is not None:
            render_assessment_session(
                student=active_student,
                assessment_service=assessment_service,
                graph_service=graph_service,
            )
        elif current_page == "assessment_results" and active_student is not None:
            render_assessment_results(
                student=active_student,
                assessment_service=assessment_service,
                lesson_service=lesson_service,
            )
        elif current_page == "mistake_review" and active_student is not None:
            render_mistake_review(
                student=active_student,
                assessment_service=assessment_service,
                graph_service=graph_service,
            )
        elif current_page == "assessment_history" and active_student is not None:
            render_assessment_history(
                student=active_student,
                assessment_service=assessment_service,
            )
        elif current_page == "developer_tools":
            render_developer_tools(
                student_service=student_service,
                document_service=document_service,
                retrieval_service=retrieval_service,
                vector_store=vector_store,
                llm_service=llm_service,
            )
        else:
            render_onboarding(
                student_service=student_service,
                document_service=document_service,
            )
    except Exception as exc:
        safe_detail = _sanitize_error_text(f"{type(exc).__name__}: {exc}")
        if _is_user_safe_error(exc):
            st.error(_sanitize_error_text(str(exc)))
            return
        _LOGGER.exception("Unhandled error rendering page '%s': %s", current_page, safe_detail)
        st.session_state["last_unexpected_error"] = {
            "page": current_page,
            "error": safe_detail,
        }
        st.error(
            "Something unexpected happened while loading this page. "
            "Please refresh or return to the dashboard."
        )
        if current_page == "developer_tools":
            st.caption(f"Diagnostic details: `{safe_detail}`")
        else:
            st.button(
                "🏠 Return to Dashboard",
                type="primary",
                key="err_return_dashboard",
                on_click=lambda: st.session_state.update({"current_page": "dashboard"}),
            )


if __name__ == "__main__":
    main()
