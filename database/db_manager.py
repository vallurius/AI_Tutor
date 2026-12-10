"""SQLite persistence layer for student profiles, study materials, indexing, and AI curricula."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Set

from config import (
    CURRICULUM_STATUS_OUTDATED,
    CURRICULUM_STATUS_READY,
    DATABASE_PATH,
    INDEX_STATUS_FAILED,
    INDEX_STATUS_INDEXED,
    INDEX_STATUS_NOT_INDEXED,
    INDEX_STATUS_PENDING_OCR,
    STATUS_FAILED,
    STATUS_PENDING,
    STATUS_PENDING_OCR,
    STATUS_PROCESSED,
)
from models.curriculum_models import (
    CurriculumAnalysisModel,
    DefinitionItem,
    FormulaItem,
    PrerequisiteItem,
    SourceReference,
    SubtopicModel,
    TopicModel,
    UnitModel,
)


def _utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class DatabaseManager:
    """Manages SQLite connections, non-destructive migrations, and parameterized CRUD queries."""

    def __init__(self, db_path: Path = DATABASE_PATH) -> None:
        self.db_path: Path = Path(db_path).resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize_database()

    @contextmanager
    def get_connection(self) -> Iterator[sqlite3.Connection]:
        """Yield a SQLite connection with foreign keys enabled and transaction handling."""
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys = ON;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    @staticmethod
    def _get_table_columns(conn: sqlite3.Connection, table_name: str) -> Set[str]:
        rows = conn.execute(f"PRAGMA table_info({table_name})").fetchall()
        return {str(r["name"]) for r in rows}

    def initialize_database(self) -> None:
        """Create Phase 1 & Phase 2 tables and apply non-destructive schema migrations."""
        with self.get_connection() as conn:
            # Phase 1 base tables (preserved)
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS students (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    grade_level TEXT NOT NULL,
                    school_name TEXT NOT NULL DEFAULT '',
                    subjects_json TEXT NOT NULL DEFAULT '[]',
                    curriculum TEXT NOT NULL DEFAULT '',
                    learning_preferences_json TEXT NOT NULL DEFAULT '[]',
                    difficulty_level TEXT NOT NULL DEFAULT 'Automatically adaptive',
                    daily_study_duration INTEGER NOT NULL DEFAULT 45,
                    preferred_break_duration INTEGER NOT NULL DEFAULT 10,
                    learning_goals TEXT NOT NULL DEFAULT '',
                    onboarding_completed INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS documents (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    student_id INTEGER NOT NULL,
                    original_filename TEXT NOT NULL,
                    stored_filename TEXT NOT NULL,
                    file_path TEXT NOT NULL,
                    extracted_path TEXT NOT NULL DEFAULT '',
                    file_extension TEXT NOT NULL,
                    file_size INTEGER NOT NULL,
                    content_hash TEXT NOT NULL,
                    subject TEXT NOT NULL,
                    unit_chapter TEXT NOT NULL DEFAULT '',
                    material_type TEXT NOT NULL,
                    description TEXT NOT NULL DEFAULT '',
                    page_count INTEGER,
                    processing_status TEXT NOT NULL,
                    status_message TEXT NOT NULL DEFAULT '',
                    requires_ocr INTEGER NOT NULL DEFAULT 0,
                    extracted_text TEXT NOT NULL DEFAULT '',
                    extracted_pages_json TEXT NOT NULL DEFAULT '[]',
                    upload_date TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (student_id) REFERENCES students(id) ON DELETE CASCADE,
                    UNIQUE (student_id, content_hash)
                );

                CREATE INDEX IF NOT EXISTS idx_documents_student_id
                    ON documents(student_id);
                CREATE INDEX IF NOT EXISTS idx_documents_student_subject
                    ON documents(student_id, subject);
                CREATE INDEX IF NOT EXISTS idx_documents_student_hash
                    ON documents(student_id, content_hash);
                """
            )

            # Non-destructive migrations for Phase 2/3/Multi-Provider columns
            self._run_migrations(conn)

            # Ensure multi-provider columns exist on llm_cache & llm_usage_log after table creation
            self._run_llm_usage_migrations(conn)

            # Phase 2 normalized curriculum, checkpoint, and LLM cache tables
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS curriculum_analyses (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    student_id INTEGER NOT NULL,
                    subject TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'not_generated',
                    analysis_version TEXT NOT NULL DEFAULT '1.0',
                    document_fingerprint TEXT NOT NULL DEFAULT '',
                    summary TEXT NOT NULL DEFAULT '',
                    inconsistencies_json TEXT NOT NULL DEFAULT '[]',
                    warnings_json TEXT NOT NULL DEFAULT '[]',
                    analyzed_at TEXT NOT NULL DEFAULT '',
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (student_id) REFERENCES students(id) ON DELETE CASCADE,
                    UNIQUE (student_id, subject)
                );

                CREATE TABLE IF NOT EXISTS curriculum_units (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    analysis_id INTEGER NOT NULL,
                    unit_uid TEXT NOT NULL,
                    name TEXT NOT NULL,
                    description TEXT NOT NULL DEFAULT '',
                    display_order INTEGER NOT NULL DEFAULT 1,
                    is_user_edited INTEGER NOT NULL DEFAULT 0,
                    FOREIGN KEY (analysis_id) REFERENCES curriculum_analyses(id) ON DELETE CASCADE,
                    UNIQUE (analysis_id, unit_uid)
                );

                CREATE TABLE IF NOT EXISTS curriculum_topics (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    analysis_id INTEGER NOT NULL,
                    unit_uid TEXT NOT NULL,
                    topic_uid TEXT NOT NULL,
                    name TEXT NOT NULL,
                    description TEXT NOT NULL DEFAULT '',
                    difficulty_level TEXT NOT NULL DEFAULT 'Intermediate',
                    estimated_study_minutes INTEGER NOT NULL DEFAULT 30,
                    key_concepts_json TEXT NOT NULL DEFAULT '[]',
                    definitions_json TEXT NOT NULL DEFAULT '[]',
                    formulas_json TEXT NOT NULL DEFAULT '[]',
                    practice_materials_json TEXT NOT NULL DEFAULT '[]',
                    related_topics_json TEXT NOT NULL DEFAULT '[]',
                    suggested_learning_order INTEGER NOT NULL DEFAULT 1,
                    assessment_status TEXT NOT NULL DEFAULT 'Not Assessed',
                    content_origin TEXT NOT NULL DEFAULT 'explicit',
                    ai_study_recommendation TEXT NOT NULL DEFAULT '',
                    is_user_edited INTEGER NOT NULL DEFAULT 0,
                    outside_exam_syllabus INTEGER NOT NULL DEFAULT 0,
                    FOREIGN KEY (analysis_id) REFERENCES curriculum_analyses(id) ON DELETE CASCADE,
                    UNIQUE (analysis_id, topic_uid)
                );

                CREATE TABLE IF NOT EXISTS curriculum_subtopics (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    topic_id INTEGER NOT NULL,
                    subtopic_uid TEXT NOT NULL,
                    name TEXT NOT NULL,
                    description TEXT NOT NULL DEFAULT '',
                    display_order INTEGER NOT NULL DEFAULT 1,
                    FOREIGN KEY (topic_id) REFERENCES curriculum_topics(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS curriculum_learning_objectives (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    topic_id INTEGER NOT NULL,
                    objective_text TEXT NOT NULL,
                    display_order INTEGER NOT NULL DEFAULT 1,
                    FOREIGN KEY (topic_id) REFERENCES curriculum_topics(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS curriculum_prerequisites (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    topic_id INTEGER NOT NULL,
                    prerequisite_name TEXT NOT NULL,
                    source TEXT NOT NULL DEFAULT 'ai_inferred',
                    reason TEXT NOT NULL DEFAULT '',
                    FOREIGN KEY (topic_id) REFERENCES curriculum_topics(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS curriculum_source_references (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    topic_id INTEGER NOT NULL,
                    document_id INTEGER,
                    document_name TEXT NOT NULL,
                    unit_chapter TEXT NOT NULL DEFAULT '',
                    page_number INTEGER,
                    material_type TEXT NOT NULL DEFAULT '',
                    excerpt_note TEXT NOT NULL DEFAULT '',
                    FOREIGN KEY (topic_id) REFERENCES curriculum_topics(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS curriculum_analysis_checkpoints (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    student_id INTEGER NOT NULL,
                    subject TEXT NOT NULL,
                    document_fingerprint TEXT NOT NULL,
                    batch_index INTEGER NOT NULL,
                    total_batches INTEGER NOT NULL,
                    batch_result_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (student_id) REFERENCES students(id) ON DELETE CASCADE,
                    UNIQUE (student_id, subject, document_fingerprint, batch_index)
                );

                CREATE TABLE IF NOT EXISTS llm_cache (
                    cache_key TEXT PRIMARY KEY,
                    provider TEXT NOT NULL DEFAULT 'groq',
                    model TEXT NOT NULL,
                    response_json TEXT NOT NULL,
                    prompt_tokens INTEGER NOT NULL DEFAULT 0,
                    completion_tokens INTEGER NOT NULL DEFAULT 0,
                    total_tokens INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS llm_usage_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    provider TEXT NOT NULL DEFAULT 'groq',
                    model TEXT NOT NULL,
                    operation TEXT NOT NULL,
                    prompt_tokens INTEGER NOT NULL DEFAULT 0,
                    completion_tokens INTEGER NOT NULL DEFAULT 0,
                    total_tokens INTEGER NOT NULL DEFAULT 0,
                    estimated_cost_usd REAL NOT NULL DEFAULT 0.0,
                    fallback_used INTEGER NOT NULL DEFAULT 0,
                    cached INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_curr_analyses_student
                    ON curriculum_analyses(student_id);
                CREATE INDEX IF NOT EXISTS idx_curr_topics_analysis
                    ON curriculum_topics(analysis_id, unit_uid);
                CREATE INDEX IF NOT EXISTS idx_curr_subtopics_topic
                    ON curriculum_subtopics(topic_id);
                CREATE INDEX IF NOT EXISTS idx_curr_prereqs_topic
                    ON curriculum_prerequisites(topic_id);
                CREATE INDEX IF NOT EXISTS idx_curr_sources_topic
                    ON curriculum_source_references(topic_id);

                -- Phase 3: Diagnostic Assessments, Question Bank, Attempts, Mastery & Mistakes
                CREATE TABLE IF NOT EXISTS question_bank (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    question_uid TEXT NOT NULL UNIQUE,
                    student_id INTEGER NOT NULL,
                    subject TEXT NOT NULL,
                    unit_id TEXT NOT NULL DEFAULT '',
                    unit_name TEXT NOT NULL DEFAULT '',
                    topic_id TEXT NOT NULL DEFAULT '',
                    topic_name TEXT NOT NULL DEFAULT '',
                    learning_objective TEXT NOT NULL DEFAULT '',
                    question_type TEXT NOT NULL,
                    question_text TEXT NOT NULL,
                    question_hash TEXT NOT NULL,
                    answer_options_json TEXT NOT NULL DEFAULT '[]',
                    correct_answer TEXT NOT NULL,
                    accepted_alternatives_json TEXT NOT NULL DEFAULT '[]',
                    explanation TEXT NOT NULL DEFAULT '',
                    step_by_step_json TEXT NOT NULL DEFAULT '[]',
                    difficulty_level TEXT NOT NULL DEFAULT 'Intermediate',
                    estimated_seconds INTEGER NOT NULL DEFAULT 60,
                    hint TEXT NOT NULL DEFAULT '',
                    common_misconception TEXT NOT NULL DEFAULT '',
                    source_references_json TEXT NOT NULL DEFAULT '[]',
                    graph_spec_json TEXT NOT NULL DEFAULT '',
                    validation_status TEXT NOT NULL DEFAULT 'valid',
                    validation_notes_json TEXT NOT NULL DEFAULT '[]',
                    times_used INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (student_id) REFERENCES students(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS assessments (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    student_id INTEGER NOT NULL,
                    subject TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    selected_units_json TEXT NOT NULL DEFAULT '[]',
                    selected_topics_json TEXT NOT NULL DEFAULT '[]',
                    requested_question_count INTEGER NOT NULL DEFAULT 10,
                    difficulty_setting TEXT NOT NULL DEFAULT 'Automatically selected',
                    question_format TEXT NOT NULL DEFAULT 'Mixed (Recommended)',
                    time_limit_minutes INTEGER,
                    status TEXT NOT NULL DEFAULT 'in_progress',
                    current_question_index INTEGER NOT NULL DEFAULT 0,
                    elapsed_seconds INTEGER NOT NULL DEFAULT 0,
                    question_ids_json TEXT NOT NULL DEFAULT '[]',
                    score_percentage REAL,
                    correct_count INTEGER NOT NULL DEFAULT 0,
                    incorrect_count INTEGER NOT NULL DEFAULT 0,
                    skipped_count INTEGER NOT NULL DEFAULT 0,
                    summary_json TEXT NOT NULL DEFAULT '{}',
                    recommendations_json TEXT NOT NULL DEFAULT '[]',
                    started_at TEXT NOT NULL,
                    paused_at TEXT NOT NULL DEFAULT '',
                    completed_at TEXT NOT NULL DEFAULT '',
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (student_id) REFERENCES students(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS assessment_answers (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    assessment_id INTEGER NOT NULL,
                    student_id INTEGER NOT NULL,
                    question_uid TEXT NOT NULL,
                    student_answer TEXT NOT NULL DEFAULT '',
                    correct_answer TEXT NOT NULL DEFAULT '',
                    is_correct INTEGER NOT NULL DEFAULT 0,
                    is_skipped INTEGER NOT NULL DEFAULT 0,
                    partial_credit REAL NOT NULL DEFAULT 0.0,
                    attempt_count INTEGER NOT NULL DEFAULT 1,
                    independent_correct INTEGER NOT NULL DEFAULT 0,
                    hint_used INTEGER NOT NULL DEFAULT 0,
                    time_taken_seconds REAL NOT NULL DEFAULT 0.0,
                    topic_id TEXT NOT NULL DEFAULT '',
                    difficulty_level TEXT NOT NULL DEFAULT 'Intermediate',
                    evaluation_method TEXT NOT NULL DEFAULT 'deterministic',
                    evaluation_confidence REAL NOT NULL DEFAULT 1.0,
                    needs_review INTEGER NOT NULL DEFAULT 0,
                    feedback TEXT NOT NULL DEFAULT '',
                    detected_error_hint TEXT NOT NULL DEFAULT '',
                    submitted_at TEXT NOT NULL,
                    FOREIGN KEY (assessment_id) REFERENCES assessments(id) ON DELETE CASCADE,
                    FOREIGN KEY (student_id) REFERENCES students(id) ON DELETE CASCADE,
                    UNIQUE (assessment_id, question_uid)
                );

                CREATE TABLE IF NOT EXISTS assessment_attempts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    assessment_id INTEGER NOT NULL,
                    student_id INTEGER NOT NULL,
                    question_uid TEXT NOT NULL,
                    attempt_number INTEGER NOT NULL DEFAULT 1,
                    student_answer TEXT NOT NULL DEFAULT '',
                    is_correct INTEGER NOT NULL DEFAULT 0,
                    partial_credit REAL NOT NULL DEFAULT 0.0,
                    hint_used INTEGER NOT NULL DEFAULT 0,
                    is_retry INTEGER NOT NULL DEFAULT 0,
                    time_taken_seconds REAL NOT NULL DEFAULT 0.0,
                    evaluation_method TEXT NOT NULL DEFAULT 'deterministic',
                    evaluation_confidence REAL NOT NULL DEFAULT 1.0,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (assessment_id) REFERENCES assessments(id) ON DELETE CASCADE,
                    FOREIGN KEY (student_id) REFERENCES students(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS topic_mastery (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    student_id INTEGER NOT NULL,
                    subject TEXT NOT NULL,
                    unit_id TEXT NOT NULL DEFAULT '',
                    unit_name TEXT NOT NULL DEFAULT '',
                    topic_id TEXT NOT NULL,
                    topic_name TEXT NOT NULL DEFAULT '',
                    mastery_percentage REAL,
                    mastery_category TEXT NOT NULL DEFAULT 'Not Assessed',
                    independent_correct INTEGER NOT NULL DEFAULT 0,
                    independent_attempted INTEGER NOT NULL DEFAULT 0,
                    hinted_correct INTEGER NOT NULL DEFAULT 0,
                    retry_correct INTEGER NOT NULL DEFAULT 0,
                    total_attempted INTEGER NOT NULL DEFAULT 0,
                    weighted_score REAL NOT NULL DEFAULT 0.0,
                    last_assessment_id INTEGER,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (student_id) REFERENCES students(id) ON DELETE CASCADE,
                    UNIQUE (student_id, subject, topic_id)
                );

                CREATE TABLE IF NOT EXISTS mistake_analyses (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    assessment_id INTEGER NOT NULL,
                    student_id INTEGER NOT NULL,
                    question_uid TEXT NOT NULL,
                    topic_id TEXT NOT NULL DEFAULT '',
                    topic_name TEXT NOT NULL DEFAULT '',
                    mistake_category TEXT NOT NULL,
                    evidence_basis TEXT NOT NULL DEFAULT 'single_response_limited',
                    explanation TEXT NOT NULL DEFAULT '',
                    relevant_concept TEXT NOT NULL DEFAULT '',
                    recommended_action TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (assessment_id) REFERENCES assessments(id) ON DELETE CASCADE,
                    FOREIGN KEY (student_id) REFERENCES students(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS question_generation_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    student_id INTEGER NOT NULL,
                    subject TEXT NOT NULL,
                    batch_key TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL,
                    requested_count INTEGER NOT NULL DEFAULT 0,
                    valid_count INTEGER NOT NULL DEFAULT 0,
                    rejected_count INTEGER NOT NULL DEFAULT 0,
                    error_message TEXT NOT NULL DEFAULT '',
                    details_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (student_id) REFERENCES students(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS assessment_generation_checkpoints (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    student_id INTEGER NOT NULL,
                    subject TEXT NOT NULL,
                    plan_fingerprint TEXT NOT NULL,
                    batch_index INTEGER NOT NULL,
                    question_ids_json TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (student_id) REFERENCES students(id) ON DELETE CASCADE,
                    UNIQUE (student_id, subject, plan_fingerprint, batch_index)
                );

                CREATE INDEX IF NOT EXISTS idx_qbank_student_subj_topic
                    ON question_bank(student_id, subject, topic_id);
                CREATE INDEX IF NOT EXISTS idx_assessments_student
                    ON assessments(student_id, subject, status);
                CREATE INDEX IF NOT EXISTS idx_answers_assessment
                    ON assessment_answers(assessment_id);
                CREATE INDEX IF NOT EXISTS idx_mastery_student_subj
                    ON topic_mastery(student_id, subject);
                CREATE INDEX IF NOT EXISTS idx_mistakes_assessment
                    ON mistake_analyses(assessment_id);

                -- Phase 4: Interactive AI Tutor Sessions, Messages & Learning Evidence
                CREATE TABLE IF NOT EXISTS tutor_sessions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    student_id INTEGER NOT NULL,
                    subject TEXT NOT NULL,
                    unit_id TEXT NOT NULL DEFAULT '',
                    unit_name TEXT NOT NULL DEFAULT '',
                    topic_id TEXT NOT NULL,
                    topic_name TEXT NOT NULL,
                    current_objective TEXT NOT NULL DEFAULT '',
                    teaching_stage TEXT NOT NULL DEFAULT 'TOPIC_SELECTED',
                    session_status TEXT NOT NULL DEFAULT 'active',
                    strategies_attempted_json TEXT NOT NULL DEFAULT '[]',
                    concepts_covered_json TEXT NOT NULL DEFAULT '[]',
                    compact_summary TEXT NOT NULL DEFAULT '',
                    recommended_next_action TEXT NOT NULL DEFAULT '',
                    active_question_json TEXT NOT NULL DEFAULT '',
                    active_hint_level INTEGER NOT NULL DEFAULT 0,
                    solution_revealed INTEGER NOT NULL DEFAULT 0,
                    total_hints_used INTEGER NOT NULL DEFAULT 0,
                    study_seconds INTEGER NOT NULL DEFAULT 0,
                    break_started_at TEXT NOT NULL DEFAULT '',
                    break_duration_minutes INTEGER NOT NULL DEFAULT 10,
                    started_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    completed_at TEXT NOT NULL DEFAULT '',
                    FOREIGN KEY (student_id) REFERENCES students(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS tutor_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id INTEGER NOT NULL,
                    student_id INTEGER NOT NULL,
                    role TEXT NOT NULL,
                    message_type TEXT NOT NULL DEFAULT 'concept_explanation',
                    teaching_stage TEXT NOT NULL DEFAULT '',
                    teaching_strategy TEXT NOT NULL DEFAULT '',
                    content TEXT NOT NULL DEFAULT '',
                    structured_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES tutor_sessions(id) ON DELETE CASCADE,
                    FOREIGN KEY (student_id) REFERENCES students(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS learning_evidence (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    student_id INTEGER NOT NULL,
                    session_id INTEGER NOT NULL,
                    subject TEXT NOT NULL,
                    unit_id TEXT NOT NULL DEFAULT '',
                    topic_id TEXT NOT NULL,
                    topic_name TEXT NOT NULL,
                    question_id TEXT NOT NULL DEFAULT '',
                    question_text TEXT NOT NULL DEFAULT '',
                    question_type TEXT NOT NULL DEFAULT 'short_answer',
                    student_answer TEXT NOT NULL DEFAULT '',
                    correct_answer TEXT NOT NULL DEFAULT '',
                    is_correct INTEGER NOT NULL DEFAULT 0,
                    independent_correct INTEGER NOT NULL DEFAULT 0,
                    hint_used INTEGER NOT NULL DEFAULT 0,
                    solution_viewed INTEGER NOT NULL DEFAULT 0,
                    attempt_number INTEGER NOT NULL DEFAULT 1,
                    evaluation_method TEXT NOT NULL DEFAULT 'deterministic',
                    misconception_note TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (student_id) REFERENCES students(id) ON DELETE CASCADE,
                    FOREIGN KEY (session_id) REFERENCES tutor_sessions(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_tutor_sessions_student
                    ON tutor_sessions(student_id, session_status, updated_at);
                CREATE INDEX IF NOT EXISTS idx_tutor_messages_session
                    ON tutor_messages(session_id, id);
                CREATE INDEX IF NOT EXISTS idx_learning_evidence_student
                    ON learning_evidence(student_id, subject, topic_id);
                """
            )

    def _run_migrations(self, conn: sqlite3.Connection) -> None:
        """Apply idempotent, non-destructive ALTER TABLE migrations on existing Phase 1 DBs."""
        student_cols = self._get_table_columns(conn, "students")
        student_migrations = [
            ("ai_consent_granted", "INTEGER NOT NULL DEFAULT 0"),
            ("ai_consent_timestamp", "TEXT NOT NULL DEFAULT ''"),
        ]
        for col_name, col_def in student_migrations:
            if col_name not in student_cols:
                conn.execute(f"ALTER TABLE students ADD COLUMN {col_name} {col_def}")

        doc_cols = self._get_table_columns(conn, "documents")
        doc_migrations = [
            ("indexing_status", "TEXT NOT NULL DEFAULT 'not_indexed'"),
            ("indexed_at", "TEXT NOT NULL DEFAULT ''"),
            ("chunk_count", "INTEGER NOT NULL DEFAULT 0"),
            ("embedding_model", "TEXT NOT NULL DEFAULT ''"),
            ("indexing_version", "TEXT NOT NULL DEFAULT ''"),
            ("indexing_error", "TEXT NOT NULL DEFAULT ''"),
            ("is_answer_key", "INTEGER NOT NULL DEFAULT 0"),
        ]
        for col_name, col_def in doc_migrations:
            if col_name not in doc_cols:
                conn.execute(f"ALTER TABLE documents ADD COLUMN {col_name} {col_def}")

        # Backfill existing OCR-required documents and answer keys cleanly
        conn.execute(
            """
            UPDATE documents
            SET indexing_status = ?
            WHERE (requires_ocr = 1 OR processing_status = ?)
              AND indexing_status = ?
            """,
            (INDEX_STATUS_PENDING_OCR, STATUS_PENDING_OCR, INDEX_STATUS_NOT_INDEXED),
        )
        conn.execute(
            """
            UPDATE documents
            SET is_answer_key = 1
            WHERE LOWER(material_type) = 'answer key' AND is_answer_key = 0
            """
        )

    def _run_llm_usage_migrations(self, conn: sqlite3.Connection) -> None:
        """Apply non-destructive multi-provider columns on existing llm_cache and llm_usage_log tables."""
        cache_cols = self._get_table_columns(conn, "llm_cache")
        if cache_cols and "provider" not in cache_cols:
            conn.execute(
                "ALTER TABLE llm_cache ADD COLUMN provider TEXT NOT NULL DEFAULT 'groq'"
            )

        usage_cols = self._get_table_columns(conn, "llm_usage_log")
        if usage_cols:
            for col_name, col_def in (
                ("provider", "TEXT NOT NULL DEFAULT 'groq'"),
                ("estimated_cost_usd", "REAL NOT NULL DEFAULT 0.0"),
                ("fallback_used", "INTEGER NOT NULL DEFAULT 0"),
            ):
                if col_name not in usage_cols:
                    conn.execute(
                        f"ALTER TABLE llm_usage_log ADD COLUMN {col_name} {col_def}"
                    )

    @staticmethod
    def _row_to_student(row: sqlite3.Row) -> Dict[str, Any]:
        """Deserialize a student database row into a structured Python dictionary."""
        return {
            "id": int(row["id"]),
            "name": str(row["name"]),
            "grade_level": str(row["grade_level"]),
            "school_name": str(row["school_name"] or ""),
            "subjects": json.loads(row["subjects_json"] or "[]"),
            "curriculum": str(row["curriculum"] or ""),
            "learning_preferences": json.loads(row["learning_preferences_json"] or "[]"),
            "difficulty_level": str(row["difficulty_level"]),
            "daily_study_duration": int(row["daily_study_duration"]),
            "preferred_break_duration": int(row["preferred_break_duration"]),
            "learning_goals": str(row["learning_goals"] or ""),
            "onboarding_completed": bool(row["onboarding_completed"]),
            "ai_consent_granted": bool(row["ai_consent_granted"]),
            "ai_consent_timestamp": str(row["ai_consent_timestamp"] or ""),
            "created_at": str(row["created_at"]),
            "updated_at": str(row["updated_at"]),
        }

    @staticmethod
    def _row_to_document(row: sqlite3.Row) -> Dict[str, Any]:
        """Deserialize a document database row into a structured Python dictionary."""
        return {
            "id": int(row["id"]),
            "student_id": int(row["student_id"]),
            "original_filename": str(row["original_filename"]),
            "stored_filename": str(row["stored_filename"]),
            "file_path": str(row["file_path"]),
            "extracted_path": str(row["extracted_path"] or ""),
            "file_extension": str(row["file_extension"]),
            "file_size": int(row["file_size"]),
            "content_hash": str(row["content_hash"]),
            "subject": str(row["subject"]),
            "unit_chapter": str(row["unit_chapter"] or ""),
            "material_type": str(row["material_type"]),
            "description": str(row["description"] or ""),
            "page_count": int(row["page_count"]) if row["page_count"] is not None else None,
            "processing_status": str(row["processing_status"]),
            "status_message": str(row["status_message"] or ""),
            "requires_ocr": bool(row["requires_ocr"]),
            "extracted_text": str(row["extracted_text"] or ""),
            "extracted_pages": json.loads(row["extracted_pages_json"] or "[]"),
            "indexing_status": str(row["indexing_status"] or INDEX_STATUS_NOT_INDEXED),
            "indexed_at": str(row["indexed_at"] or ""),
            "chunk_count": int(row["chunk_count"] or 0),
            "embedding_model": str(row["embedding_model"] or ""),
            "indexing_version": str(row["indexing_version"] or ""),
            "indexing_error": str(row["indexing_error"] or ""),
            "is_answer_key": bool(row["is_answer_key"]),
            "upload_date": str(row["upload_date"]),
            "updated_at": str(row["updated_at"]),
        }

    # ------------------------------------------------------------------
    # Student CRUD
    # ------------------------------------------------------------------

    def create_student(self, student_data: Dict[str, Any]) -> Dict[str, Any]:
        """Insert a new student profile and return the created record."""
        now = _utc_now_iso()
        with self.get_connection() as conn:
            cursor = conn.execute(
                """
                INSERT INTO students (
                    name, grade_level, school_name, subjects_json, curriculum,
                    learning_preferences_json, difficulty_level,
                    daily_study_duration, preferred_break_duration,
                    learning_goals, onboarding_completed,
                    ai_consent_granted, ai_consent_timestamp,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    student_data["name"],
                    student_data["grade_level"],
                    student_data.get("school_name", ""),
                    json.dumps(student_data.get("subjects", []), ensure_ascii=False),
                    student_data.get("curriculum", ""),
                    json.dumps(
                        student_data.get("learning_preferences", []), ensure_ascii=False
                    ),
                    student_data.get("difficulty_level", "Automatically adaptive"),
                    int(student_data.get("daily_study_duration", 45)),
                    int(student_data.get("preferred_break_duration", 10)),
                    student_data.get("learning_goals", ""),
                    1 if student_data.get("onboarding_completed", False) else 0,
                    1 if student_data.get("ai_consent_granted", False) else 0,
                    student_data.get("ai_consent_timestamp", ""),
                    now,
                    now,
                ),
            )
            student_id = int(cursor.lastrowid)

        created = self.get_student(student_id)
        if created is None:
            raise RuntimeError("Failed to retrieve newly created student profile.")
        return created

    def get_student(self, student_id: int) -> Optional[Dict[str, Any]]:
        """Retrieve a single student profile by ID."""
        with self.get_connection() as conn:
            row = conn.execute(
                "SELECT * FROM students WHERE id = ?",
                (int(student_id),),
            ).fetchone()
        return self._row_to_student(row) if row else None

    def list_students(self) -> List[Dict[str, Any]]:
        """Return all student profiles ordered by creation date ascending."""
        with self.get_connection() as conn:
            rows = conn.execute(
                "SELECT * FROM students ORDER BY created_at ASC, id ASC"
            ).fetchall()
        return [self._row_to_student(r) for r in rows]

    def update_student(
        self, student_id: int, updates: Dict[str, Any]
    ) -> Optional[Dict[str, Any]]:
        """Update an existing student profile and return the updated record."""
        existing = self.get_student(student_id)
        if existing is None:
            return None

        merged = dict(existing)
        merged.update(updates)
        now = _utc_now_iso()

        with self.get_connection() as conn:
            conn.execute(
                """
                UPDATE students
                SET name = ?,
                    grade_level = ?,
                    school_name = ?,
                    subjects_json = ?,
                    curriculum = ?,
                    learning_preferences_json = ?,
                    difficulty_level = ?,
                    daily_study_duration = ?,
                    preferred_break_duration = ?,
                    learning_goals = ?,
                    onboarding_completed = ?,
                    ai_consent_granted = ?,
                    ai_consent_timestamp = ?,
                    updated_at = ?
                WHERE id = ?
                """,
                (
                    merged["name"],
                    merged["grade_level"],
                    merged.get("school_name", ""),
                    json.dumps(merged.get("subjects", []), ensure_ascii=False),
                    merged.get("curriculum", ""),
                    json.dumps(
                        merged.get("learning_preferences", []), ensure_ascii=False
                    ),
                    merged.get("difficulty_level", "Automatically adaptive"),
                    int(merged.get("daily_study_duration", 45)),
                    int(merged.get("preferred_break_duration", 10)),
                    merged.get("learning_goals", ""),
                    1 if merged.get("onboarding_completed", False) else 0,
                    1 if merged.get("ai_consent_granted", False) else 0,
                    merged.get("ai_consent_timestamp", ""),
                    now,
                    int(student_id),
                ),
            )
        return self.get_student(student_id)

    def update_student_ai_consent(
        self, student_id: int, granted: bool
    ) -> Optional[Dict[str, Any]]:
        """Record parent or authorized user consent for external Groq AI analysis."""
        ts = _utc_now_iso() if granted else ""
        return self.update_student(
            student_id,
            {"ai_consent_granted": bool(granted), "ai_consent_timestamp": ts},
        )

    def delete_student(self, student_id: int) -> bool:
        """Delete a student profile and cascade-delete associated rows in SQLite."""
        with self.get_connection() as conn:
            cursor = conn.execute(
                "DELETE FROM students WHERE id = ?",
                (int(student_id),),
            )
            return cursor.rowcount > 0

    # ------------------------------------------------------------------
    # Document CRUD & Indexing Status (strictly scoped by student_id)
    # ------------------------------------------------------------------

    def create_document(self, doc_data: Dict[str, Any]) -> Dict[str, Any]:
        """Insert a document metadata and extraction record."""
        now = _utc_now_iso()
        requires_ocr = bool(doc_data.get("requires_ocr", False))
        default_idx_status = (
            INDEX_STATUS_PENDING_OCR if requires_ocr else INDEX_STATUS_NOT_INDEXED
        )
        is_answer_key = (
            bool(doc_data.get("is_answer_key"))
            or str(doc_data.get("material_type", "")).strip().lower() == "answer key"
        )

        with self.get_connection() as conn:
            cursor = conn.execute(
                """
                INSERT INTO documents (
                    student_id, original_filename, stored_filename, file_path,
                    extracted_path, file_extension, file_size, content_hash,
                    subject, unit_chapter, material_type, description,
                    page_count, processing_status, status_message, requires_ocr,
                    extracted_text, extracted_pages_json,
                    indexing_status, indexed_at, chunk_count, embedding_model,
                    indexing_version, indexing_error, is_answer_key,
                    upload_date, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    int(doc_data["student_id"]),
                    doc_data["original_filename"],
                    doc_data["stored_filename"],
                    doc_data["file_path"],
                    doc_data.get("extracted_path", ""),
                    doc_data["file_extension"],
                    int(doc_data["file_size"]),
                    doc_data["content_hash"],
                    doc_data["subject"],
                    doc_data.get("unit_chapter", ""),
                    doc_data["material_type"],
                    doc_data.get("description", ""),
                    doc_data.get("page_count"),
                    doc_data["processing_status"],
                    doc_data.get("status_message", ""),
                    1 if requires_ocr else 0,
                    doc_data.get("extracted_text", ""),
                    json.dumps(
                        doc_data.get("extracted_pages", []), ensure_ascii=False
                    ),
                    doc_data.get("indexing_status", default_idx_status),
                    doc_data.get("indexed_at", ""),
                    int(doc_data.get("chunk_count", 0)),
                    doc_data.get("embedding_model", ""),
                    doc_data.get("indexing_version", ""),
                    doc_data.get("indexing_error", ""),
                    1 if is_answer_key else 0,
                    doc_data.get("upload_date", now),
                    now,
                ),
            )
            doc_id = int(cursor.lastrowid)

        created = self.get_document(doc_id, int(doc_data["student_id"]))
        if created is None:
            raise RuntimeError("Failed to retrieve newly created document record.")
        return created

    def update_document_extracted_path(
        self, document_id: int, student_id: int, extracted_path: str
    ) -> None:
        """Update the persisted extracted-JSON artifact path for a document."""
        with self.get_connection() as conn:
            conn.execute(
                """
                UPDATE documents
                SET extracted_path = ?, updated_at = ?
                WHERE id = ? AND student_id = ?
                """,
                (extracted_path, _utc_now_iso(), int(document_id), int(student_id)),
            )

    def update_document_extraction(
        self,
        document_id: int,
        student_id: int,
        processing_status: str,
        status_message: str,
        requires_ocr: bool,
        extracted_text: str,
        extracted_pages: List[Dict[str, Any]],
        page_count: Optional[int],
    ) -> Optional[Dict[str, Any]]:
        """Update extraction content and readiness fields after re-running extraction/OCR."""
        now = _utc_now_iso()
        idx_status = (
            INDEX_STATUS_PENDING_OCR if requires_ocr else INDEX_STATUS_NOT_INDEXED
        )
        with self.get_connection() as conn:
            cursor = conn.execute(
                """
                UPDATE documents
                SET processing_status = ?,
                    status_message = ?,
                    requires_ocr = ?,
                    extracted_text = ?,
                    extracted_pages_json = ?,
                    page_count = ?,
                    indexing_status = ?,
                    chunk_count = 0,
                    indexing_error = '',
                    updated_at = ?
                WHERE id = ? AND student_id = ?
                """,
                (
                    processing_status,
                    status_message,
                    1 if requires_ocr else 0,
                    extracted_text,
                    json.dumps(extracted_pages, ensure_ascii=False),
                    page_count,
                    idx_status,
                    now,
                    int(document_id),
                    int(student_id),
                ),
            )
            if cursor.rowcount == 0:
                return None
        return self.get_document(document_id, student_id)

    def update_document_indexing_status(
        self,
        document_id: int,
        student_id: int,
        indexing_status: str,
        chunk_count: int = 0,
        embedding_model: str = "",
        indexing_version: str = "",
        indexing_error: str = "",
        indexed_at: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Persist document vector-indexing status and metadata."""
        now = _utc_now_iso()
        ts = indexed_at if indexed_at is not None else (
            now if indexing_status == INDEX_STATUS_INDEXED else ""
        )
        with self.get_connection() as conn:
            cursor = conn.execute(
                """
                UPDATE documents
                SET indexing_status = ?,
                    indexed_at = ?,
                    chunk_count = ?,
                    embedding_model = ?,
                    indexing_version = ?,
                    indexing_error = ?,
                    updated_at = ?
                WHERE id = ? AND student_id = ?
                """,
                (
                    indexing_status,
                    ts,
                    int(chunk_count),
                    embedding_model,
                    indexing_version,
                    indexing_error,
                    now,
                    int(document_id),
                    int(student_id),
                ),
            )
            if cursor.rowcount == 0:
                return None
        return self.get_document(document_id, student_id)

    def get_document(
        self, document_id: int, student_id: int
    ) -> Optional[Dict[str, Any]]:
        """Retrieve a document only if it belongs to the specified student."""
        with self.get_connection() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE id = ? AND student_id = ?",
                (int(document_id), int(student_id)),
            ).fetchone()
        return self._row_to_document(row) if row else None

    def find_document_by_hash(
        self, student_id: int, content_hash: str
    ) -> Optional[Dict[str, Any]]:
        """Check whether a student has already uploaded a file with the given hash."""
        with self.get_connection() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE student_id = ? AND content_hash = ?",
                (int(student_id), content_hash),
            ).fetchone()
        return self._row_to_document(row) if row else None

    def list_documents(
        self,
        student_id: int,
        search_query: str = "",
        subject: str = "",
        unit_chapter: str = "",
        material_type: str = "",
        processing_status: str = "",
    ) -> List[Dict[str, Any]]:
        """List documents belonging strictly to student_id with optional filters."""
        clauses: List[str] = ["student_id = ?"]
        params: List[Any] = [int(student_id)]

        if search_query and search_query.strip():
            clauses.append("LOWER(original_filename) LIKE ?")
            params.append(f"%{search_query.strip().lower()}%")

        if subject and subject != "All":
            clauses.append("subject = ?")
            params.append(subject)

        if unit_chapter and unit_chapter != "All":
            clauses.append("unit_chapter = ?")
            params.append(unit_chapter)

        if material_type and material_type != "All":
            clauses.append("material_type = ?")
            params.append(material_type)

        if processing_status and processing_status != "All":
            clauses.append("processing_status = ?")
            params.append(processing_status)

        where_sql = " AND ".join(clauses)
        query = f"SELECT * FROM documents WHERE {where_sql} ORDER BY upload_date DESC, id DESC"

        with self.get_connection() as conn:
            rows = conn.execute(query, tuple(params)).fetchall()
        return [self._row_to_document(r) for r in rows]

    def update_document_metadata(
        self,
        document_id: int,
        student_id: int,
        subject: str,
        unit_chapter: str,
        material_type: str,
        description: str,
    ) -> Optional[Dict[str, Any]]:
        """Update editable metadata for a document owned by student_id."""
        now = _utc_now_iso()
        is_answer_key = 1 if material_type.strip().lower() == "answer key" else 0
        with self.get_connection() as conn:
            cursor = conn.execute(
                """
                UPDATE documents
                SET subject = ?,
                    unit_chapter = ?,
                    material_type = ?,
                    description = ?,
                    is_answer_key = ?,
                    updated_at = ?
                WHERE id = ? AND student_id = ?
                """,
                (
                    subject,
                    unit_chapter,
                    material_type,
                    description,
                    is_answer_key,
                    now,
                    int(document_id),
                    int(student_id),
                ),
            )
            if cursor.rowcount == 0:
                return None
        return self.get_document(document_id, student_id)

    def delete_document(self, document_id: int, student_id: int) -> bool:
        """Delete a document record belonging to student_id."""
        with self.get_connection() as conn:
            cursor = conn.execute(
                "DELETE FROM documents WHERE id = ? AND student_id = ?",
                (int(document_id), int(student_id)),
            )
            return cursor.rowcount > 0

    def get_student_document_stats(self, student_id: int) -> Dict[str, Any]:
        """Compute aggregate counts, indexing totals, and per-subject totals for a student."""
        with self.get_connection() as conn:
            rows = conn.execute(
                """
                SELECT subject, processing_status, indexing_status,
                       COUNT(*) AS cnt, COALESCE(SUM(chunk_count), 0) AS chunks
                FROM documents
                WHERE student_id = ?
                GROUP BY subject, processing_status, indexing_status
                """,
                (int(student_id),),
            ).fetchall()

        total = 0
        processed = 0
        pending = 0
        pending_ocr = 0
        failed = 0
        indexed = 0
        not_indexed = 0
        index_failed = 0
        total_chunks = 0
        by_subject: Dict[str, int] = {}

        for row in rows:
            cnt = int(row["cnt"])
            subj = str(row["subject"])
            status = str(row["processing_status"])
            idx_status = str(row["indexing_status"] or INDEX_STATUS_NOT_INDEXED)
            total += cnt
            total_chunks += int(row["chunks"] or 0)
            by_subject[subj] = by_subject.get(subj, 0) + cnt

            if status == STATUS_PROCESSED:
                processed += cnt
            elif status == STATUS_PENDING_OCR:
                pending_ocr += cnt
                pending += cnt
            elif status == STATUS_PENDING:
                pending += cnt
            elif status == STATUS_FAILED:
                failed += cnt

            if idx_status == INDEX_STATUS_INDEXED:
                indexed += cnt
            elif idx_status == INDEX_STATUS_NOT_INDEXED:
                not_indexed += cnt
            elif idx_status == INDEX_STATUS_FAILED:
                index_failed += cnt

        return {
            "total_documents": total,
            "processed_documents": processed,
            "pending_documents": pending,
            "pending_ocr_documents": pending_ocr,
            "failed_documents": failed,
            "indexed_documents": indexed,
            "not_indexed_documents": not_indexed,
            "index_failed_documents": index_failed,
            "total_chunks": total_chunks,
            "counts_by_subject": by_subject,
        }

    # ------------------------------------------------------------------
    # Phase 2: Curriculum Analysis Persistence & Caching
    # ------------------------------------------------------------------

    def save_curriculum_analysis(
        self, analysis: CurriculumAnalysisModel
    ) -> CurriculumAnalysisModel:
        """Persist a validated CurriculumAnalysisModel across normalized SQLite tables."""
        analysis.assign_stable_ids()
        now = _utc_now_iso()
        analyzed_at = analysis.analyzed_at or now
        analysis.analyzed_at = analyzed_at

        with self.get_connection() as conn:
            existing = conn.execute(
                "SELECT id FROM curriculum_analyses WHERE student_id = ? AND subject = ?",
                (int(analysis.student_id), analysis.subject),
            ).fetchone()

            if existing is not None:
                analysis_id = int(existing["id"])
                conn.execute(
                    """
                    UPDATE curriculum_analyses
                    SET status = ?,
                        analysis_version = ?,
                        document_fingerprint = ?,
                        summary = ?,
                        inconsistencies_json = ?,
                        warnings_json = ?,
                        analyzed_at = ?,
                        updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        analysis.curriculum_status,
                        analysis.analysis_version,
                        analysis.document_fingerprint,
                        analysis.summary,
                        json.dumps(analysis.inconsistencies, ensure_ascii=False),
                        json.dumps(analysis.material_gaps_or_warnings, ensure_ascii=False),
                        analyzed_at,
                        now,
                        analysis_id,
                    ),
                )
                # Clear child hierarchy (ON DELETE CASCADE cleans subtopics/objectives/prereqs/sources)
                conn.execute(
                    "DELETE FROM curriculum_units WHERE analysis_id = ?", (analysis_id,)
                )
                conn.execute(
                    "DELETE FROM curriculum_topics WHERE analysis_id = ?", (analysis_id,)
                )
            else:
                cursor = conn.execute(
                    """
                    INSERT INTO curriculum_analyses (
                        student_id, subject, status, analysis_version,
                        document_fingerprint, summary, inconsistencies_json,
                        warnings_json, analyzed_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        int(analysis.student_id),
                        analysis.subject,
                        analysis.curriculum_status,
                        analysis.analysis_version,
                        analysis.document_fingerprint,
                        analysis.summary,
                        json.dumps(analysis.inconsistencies, ensure_ascii=False),
                        json.dumps(analysis.material_gaps_or_warnings, ensure_ascii=False),
                        analyzed_at,
                        now,
                    ),
                )
                analysis_id = int(cursor.lastrowid)

            for u_order, unit in enumerate(analysis.units, start=1):
                conn.execute(
                    """
                    INSERT INTO curriculum_units (
                        analysis_id, unit_uid, name, description, display_order, is_user_edited
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        analysis_id,
                        unit.unit_id,
                        unit.name,
                        unit.description,
                        unit.display_order or u_order,
                        1 if unit.is_user_edited else 0,
                    ),
                )

                for topic in unit.topics:
                    t_cursor = conn.execute(
                        """
                        INSERT INTO curriculum_topics (
                            analysis_id, unit_uid, topic_uid, name, description,
                            difficulty_level, estimated_study_minutes,
                            key_concepts_json, definitions_json, formulas_json,
                            practice_materials_json, related_topics_json,
                            suggested_learning_order, assessment_status,
                            content_origin, ai_study_recommendation,
                            is_user_edited, outside_exam_syllabus
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            analysis_id,
                            unit.unit_id,
                            topic.topic_id,
                            topic.name,
                            topic.description,
                            topic.difficulty_level,
                            int(topic.estimated_study_minutes),
                            json.dumps(topic.key_concepts, ensure_ascii=False),
                            json.dumps(
                                [d.model_dump() for d in topic.definitions],
                                ensure_ascii=False,
                            ),
                            json.dumps(
                                [f.model_dump() for f in topic.important_formulas],
                                ensure_ascii=False,
                            ),
                            json.dumps(
                                topic.available_practice_materials, ensure_ascii=False
                            ),
                            json.dumps(topic.related_topics, ensure_ascii=False),
                            int(topic.suggested_learning_order),
                            "Not Assessed",
                            topic.content_origin,
                            topic.ai_study_recommendation,
                            1 if topic.is_user_edited else 0,
                            1 if topic.outside_exam_syllabus else 0,
                        ),
                    )
                    topic_db_id = int(t_cursor.lastrowid)

                    for s_order, sub in enumerate(topic.subtopics, start=1):
                        conn.execute(
                            """
                            INSERT INTO curriculum_subtopics (
                                topic_id, subtopic_uid, name, description, display_order
                            ) VALUES (?, ?, ?, ?, ?)
                            """,
                            (
                                topic_db_id,
                                sub.subtopic_id,
                                sub.name,
                                sub.description,
                                s_order,
                            ),
                        )

                    for o_order, obj in enumerate(topic.learning_objectives, start=1):
                        conn.execute(
                            """
                            INSERT INTO curriculum_learning_objectives (
                                topic_id, objective_text, display_order
                            ) VALUES (?, ?, ?)
                            """,
                            (topic_db_id, obj, o_order),
                        )

                    for prereq in topic.prerequisites:
                        conn.execute(
                            """
                            INSERT INTO curriculum_prerequisites (
                                topic_id, prerequisite_name, source, reason
                            ) VALUES (?, ?, ?, ?)
                            """,
                            (
                                topic_db_id,
                                prereq.name,
                                prereq.source,
                                prereq.reason,
                            ),
                        )

                    for ref in topic.source_references:
                        conn.execute(
                            """
                            INSERT INTO curriculum_source_references (
                                topic_id, document_id, document_name, unit_chapter,
                                page_number, material_type, excerpt_note
                            ) VALUES (?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                topic_db_id,
                                ref.document_id,
                                ref.document_name,
                                ref.unit_chapter,
                                ref.page_number,
                                ref.material_type,
                                ref.excerpt_note,
                            ),
                        )

        loaded = self.get_curriculum_analysis(analysis.student_id, analysis.subject)
        return loaded if loaded is not None else analysis

    def get_curriculum_analysis(
        self, student_id: int, subject: str
    ) -> Optional[CurriculumAnalysisModel]:
        """Reconstruct a full CurriculumAnalysisModel from normalized SQLite tables."""
        with self.get_connection() as conn:
            a_row = conn.execute(
                "SELECT * FROM curriculum_analyses WHERE student_id = ? AND subject = ?",
                (int(student_id), subject),
            ).fetchone()
            if a_row is None:
                return None

            analysis_id = int(a_row["id"])
            unit_rows = conn.execute(
                """
                SELECT * FROM curriculum_units
                WHERE analysis_id = ?
                ORDER BY display_order ASC, id ASC
                """,
                (analysis_id,),
            ).fetchall()

            topic_rows = conn.execute(
                """
                SELECT * FROM curriculum_topics
                WHERE analysis_id = ?
                ORDER BY suggested_learning_order ASC, id ASC
                """,
                (analysis_id,),
            ).fetchall()

            topics_by_unit: Dict[str, List[TopicModel]] = {}
            for t_row in topic_rows:
                topic_db_id = int(t_row["id"])

                sub_rows = conn.execute(
                    """
                    SELECT * FROM curriculum_subtopics
                    WHERE topic_id = ?
                    ORDER BY display_order ASC, id ASC
                    """,
                    (topic_db_id,),
                ).fetchall()
                obj_rows = conn.execute(
                    """
                    SELECT objective_text FROM curriculum_learning_objectives
                    WHERE topic_id = ?
                    ORDER BY display_order ASC, id ASC
                    """,
                    (topic_db_id,),
                ).fetchall()
                prereq_rows = conn.execute(
                    "SELECT * FROM curriculum_prerequisites WHERE topic_id = ? ORDER BY id ASC",
                    (topic_db_id,),
                ).fetchall()
                ref_rows = conn.execute(
                    "SELECT * FROM curriculum_source_references WHERE topic_id = ? ORDER BY id ASC",
                    (topic_db_id,),
                ).fetchall()

                topic = TopicModel(
                    topic_id=str(t_row["topic_uid"]),
                    name=str(t_row["name"]),
                    description=str(t_row["description"] or ""),
                    difficulty_level=str(t_row["difficulty_level"]),
                    estimated_study_minutes=int(t_row["estimated_study_minutes"]),
                    subtopics=[
                        SubtopicModel(
                            subtopic_id=str(sr["subtopic_uid"]),
                            name=str(sr["name"]),
                            description=str(sr["description"] or ""),
                        )
                        for sr in sub_rows
                    ],
                    learning_objectives=[str(orow["objective_text"]) for orow in obj_rows],
                    key_concepts=json.loads(t_row["key_concepts_json"] or "[]"),
                    definitions=[
                        DefinitionItem(**d)
                        for d in json.loads(t_row["definitions_json"] or "[]")
                    ],
                    important_formulas=[
                        FormulaItem(**f)
                        for f in json.loads(t_row["formulas_json"] or "[]")
                    ],
                    prerequisites=[
                        PrerequisiteItem(
                            name=str(pr["prerequisite_name"]),
                            source=str(pr["source"]),
                            reason=str(pr["reason"] or ""),
                        )
                        for pr in prereq_rows
                    ],
                    available_practice_materials=json.loads(
                        t_row["practice_materials_json"] or "[]"
                    ),
                    related_topics=json.loads(t_row["related_topics_json"] or "[]"),
                    source_references=[
                        SourceReference(
                            document_id=rr["document_id"],
                            document_name=str(rr["document_name"]),
                            unit_chapter=str(rr["unit_chapter"] or ""),
                            page_number=rr["page_number"],
                            material_type=str(rr["material_type"] or ""),
                            excerpt_note=str(rr["excerpt_note"] or ""),
                        )
                        for rr in ref_rows
                    ],
                    suggested_learning_order=int(t_row["suggested_learning_order"]),
                    assessment_status="Not Assessed",
                    content_origin=str(t_row["content_origin"] or "explicit"),
                    ai_study_recommendation=str(t_row["ai_study_recommendation"] or ""),
                    is_user_edited=bool(t_row["is_user_edited"]),
                    outside_exam_syllabus=bool(t_row["outside_exam_syllabus"]),
                )
                topics_by_unit.setdefault(str(t_row["unit_uid"]), []).append(topic)

            units: List[UnitModel] = []
            for u_row in unit_rows:
                u_uid = str(u_row["unit_uid"])
                units.append(
                    UnitModel(
                        unit_id=u_uid,
                        name=str(u_row["name"]),
                        description=str(u_row["description"] or ""),
                        display_order=int(u_row["display_order"]),
                        topics=topics_by_unit.get(u_uid, []),
                        is_user_edited=bool(u_row["is_user_edited"]),
                    )
                )

            return CurriculumAnalysisModel(
                student_id=int(a_row["student_id"]),
                subject=str(a_row["subject"]),
                curriculum_status=str(a_row["status"]),
                analysis_version=str(a_row["analysis_version"]),
                document_fingerprint=str(a_row["document_fingerprint"] or ""),
                analyzed_at=str(a_row["analyzed_at"] or ""),
                summary=str(a_row["summary"] or ""),
                inconsistencies=json.loads(a_row["inconsistencies_json"] or "[]"),
                material_gaps_or_warnings=json.loads(a_row["warnings_json"] or "[]"),
                units=units,
            )

    def list_curriculum_summaries(self, student_id: int) -> List[Dict[str, Any]]:
        """Return lightweight per-subject curriculum summary metrics for a student."""
        with self.get_connection() as conn:
            rows = conn.execute(
                """
                SELECT
                    ca.id,
                    ca.subject,
                    ca.status,
                    ca.analysis_version,
                    ca.document_fingerprint,
                    ca.analyzed_at,
                    (SELECT COUNT(*) FROM curriculum_units cu WHERE cu.analysis_id = ca.id) AS unit_count,
                    (SELECT COUNT(*) FROM curriculum_topics ct WHERE ct.analysis_id = ca.id) AS topic_count,
                    (SELECT COUNT(*)
                     FROM curriculum_subtopics cs
                     JOIN curriculum_topics ct2 ON cs.topic_id = ct2.id
                     WHERE ct2.analysis_id = ca.id) AS subtopic_count,
                    (SELECT COALESCE(SUM(ct3.estimated_study_minutes), 0)
                     FROM curriculum_topics ct3
                     WHERE ct3.analysis_id = ca.id AND ct3.outside_exam_syllabus = 0) AS total_study_minutes
                FROM curriculum_analyses ca
                WHERE ca.student_id = ?
                ORDER BY ca.subject ASC
                """,
                (int(student_id),),
            ).fetchall()

        return [
            {
                "analysis_id": int(r["id"]),
                "subject": str(r["subject"]),
                "status": str(r["status"]),
                "analysis_version": str(r["analysis_version"]),
                "document_fingerprint": str(r["document_fingerprint"] or ""),
                "analyzed_at": str(r["analyzed_at"] or ""),
                "unit_count": int(r["unit_count"] or 0),
                "topic_count": int(r["topic_count"] or 0),
                "subtopic_count": int(r["subtopic_count"] or 0),
                "total_study_minutes": int(r["total_study_minutes"] or 0),
            }
            for r in rows
        ]

    def mark_curriculum_outdated(
        self, student_id: int, subject: Optional[str] = None
    ) -> int:
        """Mark cached curriculum analysis as outdated when materials or settings change."""
        now = _utc_now_iso()
        with self.get_connection() as conn:
            if subject:
                cursor = conn.execute(
                    """
                    UPDATE curriculum_analyses
                    SET status = ?, updated_at = ?
                    WHERE student_id = ? AND subject = ?
                      AND status IN (?, 'insufficient_materials')
                    """,
                    (
                        CURRICULUM_STATUS_OUTDATED,
                        now,
                        int(student_id),
                        subject,
                        CURRICULUM_STATUS_READY,
                    ),
                )
            else:
                cursor = conn.execute(
                    """
                    UPDATE curriculum_analyses
                    SET status = ?, updated_at = ?
                    WHERE student_id = ?
                      AND status IN (?, 'insufficient_materials')
                    """,
                    (
                        CURRICULUM_STATUS_OUTDATED,
                        now,
                        int(student_id),
                        CURRICULUM_STATUS_READY,
                    ),
                )
            return cursor.rowcount

    def set_curriculum_status(
        self,
        student_id: int,
        subject: str,
        status: str,
        summary: Optional[str] = None,
    ) -> None:
        """Upsert or update the status of a subject curriculum analysis."""
        now = _utc_now_iso()
        with self.get_connection() as conn:
            existing = conn.execute(
                "SELECT id FROM curriculum_analyses WHERE student_id = ? AND subject = ?",
                (int(student_id), subject),
            ).fetchone()
            if existing is None:
                conn.execute(
                    """
                    INSERT INTO curriculum_analyses (
                        student_id, subject, status, summary, updated_at
                    ) VALUES (?, ?, ?, ?, ?)
                    """,
                    (int(student_id), subject, status, summary or "", now),
                )
            else:
                if summary is not None:
                    conn.execute(
                        """
                        UPDATE curriculum_analyses
                        SET status = ?, summary = ?, updated_at = ?
                        WHERE id = ?
                        """,
                        (status, summary, now, int(existing["id"])),
                    )
                else:
                    conn.execute(
                        """
                        UPDATE curriculum_analyses
                        SET status = ?, updated_at = ?
                        WHERE id = ?
                        """,
                        (status, now, int(existing["id"])),
                    )

    # ------------------------------------------------------------------
    # Intermediate Analysis Checkpoints (for resumable batch processing)
    # ------------------------------------------------------------------

    def save_analysis_checkpoint(
        self,
        student_id: int,
        subject: str,
        document_fingerprint: str,
        batch_index: int,
        total_batches: int,
        batch_result: Dict[str, Any],
    ) -> None:
        """Persist an intermediate batch result so interrupted runs can resume."""
        now = _utc_now_iso()
        with self.get_connection() as conn:
            conn.execute(
                """
                INSERT INTO curriculum_analysis_checkpoints (
                    student_id, subject, document_fingerprint,
                    batch_index, total_batches, batch_result_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(student_id, subject, document_fingerprint, batch_index)
                DO UPDATE SET batch_result_json = excluded.batch_result_json,
                              total_batches = excluded.total_batches,
                              created_at = excluded.created_at
                """,
                (
                    int(student_id),
                    subject,
                    document_fingerprint,
                    int(batch_index),
                    int(total_batches),
                    json.dumps(batch_result, ensure_ascii=False),
                    now,
                ),
            )

    def get_analysis_checkpoints(
        self, student_id: int, subject: str, document_fingerprint: str
    ) -> Dict[int, Dict[str, Any]]:
        """Retrieve completed batch checkpoints matching the current document fingerprint."""
        with self.get_connection() as conn:
            rows = conn.execute(
                """
                SELECT batch_index, batch_result_json
                FROM curriculum_analysis_checkpoints
                WHERE student_id = ? AND subject = ? AND document_fingerprint = ?
                ORDER BY batch_index ASC
                """,
                (int(student_id), subject, document_fingerprint),
            ).fetchall()
        return {
            int(r["batch_index"]): json.loads(r["batch_result_json"]) for r in rows
        }

    def clear_analysis_checkpoints(self, student_id: int, subject: str) -> None:
        """Delete intermediate batch checkpoints after analysis completes or resets."""
        with self.get_connection() as conn:
            conn.execute(
                "DELETE FROM curriculum_analysis_checkpoints WHERE student_id = ? AND subject = ?",
                (int(student_id), subject),
            )

    # ------------------------------------------------------------------
    # LLM Response Cache & API Usage Tracking
    # ------------------------------------------------------------------

    def get_cached_llm_response(self, cache_key: str) -> Optional[Dict[str, Any]]:
        """Look up a previously cached structured JSON LLM response."""
        with self.get_connection() as conn:
            row = conn.execute(
                "SELECT * FROM llm_cache WHERE cache_key = ?",
                (cache_key,),
            ).fetchone()
        if row is None:
            return None
        return {
            "cache_key": str(row["cache_key"]),
            "provider": str(row["provider"] or "groq"),
            "model": str(row["model"]),
            "response_json": str(row["response_json"]),
            "prompt_tokens": int(row["prompt_tokens"]),
            "completion_tokens": int(row["completion_tokens"]),
            "total_tokens": int(row["total_tokens"]),
            "created_at": str(row["created_at"]),
        }

    def save_cached_llm_response(
        self,
        cache_key: str,
        model: str,
        response_json: str,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        total_tokens: int = 0,
        provider: str = "groq",
    ) -> None:
        """Cache a validated LLM JSON response."""
        now = _utc_now_iso()
        with self.get_connection() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO llm_cache (
                    cache_key, provider, model, response_json,
                    prompt_tokens, completion_tokens, total_tokens, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    cache_key,
                    provider,
                    model,
                    response_json,
                    int(prompt_tokens),
                    int(completion_tokens),
                    int(total_tokens),
                    now,
                ),
            )

    def log_llm_usage(
        self,
        model: str,
        operation: str,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        total_tokens: int = 0,
        cached: bool = False,
        provider: str = "groq",
        estimated_cost_usd: float = 0.0,
        fallback_used: bool = False,
    ) -> None:
        """Record LLM request, provider, token usage, fallback flag, and estimated cost."""
        with self.get_connection() as conn:
            conn.execute(
                """
                INSERT INTO llm_usage_log (
                    provider, model, operation, prompt_tokens, completion_tokens,
                    total_tokens, estimated_cost_usd, fallback_used, cached, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    provider,
                    model,
                    operation,
                    int(prompt_tokens),
                    int(completion_tokens),
                    int(total_tokens),
                    float(estimated_cost_usd),
                    1 if fallback_used else 0,
                    1 if cached else 0,
                    _utc_now_iso(),
                ),
            )

    def get_daily_spend_usd(self, provider: Optional[str] = None) -> float:
        """Return total estimated USD spend for today (UTC) across live non-cached calls."""
        today_prefix = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        with self.get_connection() as conn:
            if provider:
                row = conn.execute(
                    """
                    SELECT COALESCE(SUM(estimated_cost_usd), 0.0) AS spend
                    FROM llm_usage_log
                    WHERE cached = 0 AND provider = ? AND created_at LIKE ?
                    """,
                    (provider, f"{today_prefix}%"),
                ).fetchone()
            else:
                row = conn.execute(
                    """
                    SELECT COALESCE(SUM(estimated_cost_usd), 0.0) AS spend
                    FROM llm_usage_log
                    WHERE cached = 0 AND created_at LIKE ?
                    """,
                    (f"{today_prefix}%",),
                ).fetchone()
        return round(float(row["spend"] or 0.0), 6)

    def get_llm_usage_summary(self) -> Dict[str, Any]:
        """Return aggregate LLM API usage, cache hits, and estimated cost metrics."""
        with self.get_connection() as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_calls,
                    SUM(CASE WHEN cached = 1 THEN 1 ELSE 0 END) AS cache_hits,
                    SUM(CASE WHEN fallback_used = 1 THEN 1 ELSE 0 END) AS fallback_calls,
                    COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens,
                    COALESCE(SUM(completion_tokens), 0) AS completion_tokens,
                    COALESCE(SUM(total_tokens), 0) AS total_tokens,
                    COALESCE(SUM(estimated_cost_usd), 0.0) AS estimated_cost_usd
                FROM llm_usage_log
                """
            ).fetchone()
        return {
            "total_calls": int(row["total_calls"] or 0),
            "cache_hits": int(row["cache_hits"] or 0),
            "fallback_calls": int(row["fallback_calls"] or 0),
            "prompt_tokens": int(row["prompt_tokens"] or 0),
            "completion_tokens": int(row["completion_tokens"] or 0),
            "total_tokens": int(row["total_tokens"] or 0),
            "estimated_cost_usd": round(float(row["estimated_cost_usd"] or 0.0), 6),
            "today_spend_usd": self.get_daily_spend_usd(),
        }

    def get_llm_usage_by_provider(self) -> Dict[str, Dict[str, Any]]:
        """Return per-provider breakdown of calls, tokens, fallbacks, and estimated costs."""
        today_prefix = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        with self.get_connection() as conn:
            rows = conn.execute(
                """
                SELECT
                    provider,
                    COUNT(*) AS total_calls,
                    SUM(CASE WHEN cached = 1 THEN 1 ELSE 0 END) AS cache_hits,
                    SUM(CASE WHEN fallback_used = 1 THEN 1 ELSE 0 END) AS fallback_calls,
                    COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens,
                    COALESCE(SUM(completion_tokens), 0) AS completion_tokens,
                    COALESCE(SUM(total_tokens), 0) AS total_tokens,
                    COALESCE(SUM(estimated_cost_usd), 0.0) AS estimated_cost_usd,
                    COALESCE(SUM(CASE WHEN cached = 0 AND created_at LIKE ? THEN estimated_cost_usd ELSE 0.0 END), 0.0) AS today_spend_usd
                FROM llm_usage_log
                GROUP BY provider
                ORDER BY provider ASC
                """,
                (f"{today_prefix}%",),
            ).fetchall()

        breakdown: Dict[str, Dict[str, Any]] = {}
        for r in rows:
            prov = str(r["provider"] or "groq")
            breakdown[prov] = {
                "provider": prov,
                "total_calls": int(r["total_calls"] or 0),
                "cache_hits": int(r["cache_hits"] or 0),
                "fallback_calls": int(r["fallback_calls"] or 0),
                "prompt_tokens": int(r["prompt_tokens"] or 0),
                "completion_tokens": int(r["completion_tokens"] or 0),
                "total_tokens": int(r["total_tokens"] or 0),
                "estimated_cost_usd": round(float(r["estimated_cost_usd"] or 0.0), 6),
                "today_spend_usd": round(float(r["today_spend_usd"] or 0.0), 6),
            }
        return breakdown

    # ------------------------------------------------------------------
    # Phase 3: Question Bank, Assessments, Answers, Mastery & Mistakes
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_question_dict(row: sqlite3.Row) -> Dict[str, Any]:
        graph_raw = row["graph_spec_json"] or ""
        return {
            "question_id": str(row["question_uid"]),
            "student_id": int(row["student_id"]),
            "subject": str(row["subject"]),
            "unit_id": str(row["unit_id"] or ""),
            "unit_name": str(row["unit_name"] or ""),
            "topic_id": str(row["topic_id"] or ""),
            "topic_name": str(row["topic_name"] or ""),
            "learning_objective": str(row["learning_objective"] or ""),
            "question_type": str(row["question_type"]),
            "question_text": str(row["question_text"]),
            "question_hash": str(row["question_hash"]),
            "answer_options": json.loads(row["answer_options_json"] or "[]"),
            "correct_answer": str(row["correct_answer"]),
            "accepted_alternative_answers": json.loads(
                row["accepted_alternatives_json"] or "[]"
            ),
            "explanation": str(row["explanation"] or ""),
            "step_by_step_solution": json.loads(row["step_by_step_json"] or "[]"),
            "difficulty_level": str(row["difficulty_level"]),
            "estimated_completion_seconds": int(row["estimated_seconds"] or 60),
            "hint": str(row["hint"] or ""),
            "common_misconception": str(row["common_misconception"] or ""),
            "source_references": json.loads(row["source_references_json"] or "[]"),
            "graph_spec": json.loads(graph_raw) if graph_raw else None,
            "validation_status": str(row["validation_status"]),
            "validation_notes": json.loads(row["validation_notes_json"] or "[]"),
            "times_used": int(row["times_used"] or 0),
            "created_at": str(row["created_at"]),
        }

    def save_question(self, q_data: Dict[str, Any]) -> Dict[str, Any]:
        """Persist a validated question in the student-isolated question bank."""
        now = _utc_now_iso()
        graph_json = (
            json.dumps(q_data["graph_spec"], ensure_ascii=False)
            if q_data.get("graph_spec")
            else ""
        )
        with self.get_connection() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO question_bank (
                    question_uid, student_id, subject, unit_id, unit_name,
                    topic_id, topic_name, learning_objective, question_type,
                    question_text, question_hash, answer_options_json,
                    correct_answer, accepted_alternatives_json, explanation,
                    step_by_step_json, difficulty_level, estimated_seconds,
                    hint, common_misconception, source_references_json,
                    graph_spec_json, validation_status, validation_notes_json,
                    times_used, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    q_data["question_id"],
                    int(q_data["student_id"]),
                    q_data["subject"],
                    q_data.get("unit_id", ""),
                    q_data.get("unit_name", ""),
                    q_data.get("topic_id", ""),
                    q_data.get("topic_name", ""),
                    q_data.get("learning_objective", ""),
                    q_data["question_type"],
                    q_data["question_text"],
                    q_data["question_hash"],
                    json.dumps(q_data.get("answer_options", []), ensure_ascii=False),
                    q_data["correct_answer"],
                    json.dumps(
                        q_data.get("accepted_alternative_answers", []),
                        ensure_ascii=False,
                    ),
                    q_data.get("explanation", ""),
                    json.dumps(
                        q_data.get("step_by_step_solution", []), ensure_ascii=False
                    ),
                    q_data.get("difficulty_level", "Intermediate"),
                    int(q_data.get("estimated_completion_seconds", 60)),
                    q_data.get("hint", ""),
                    q_data.get("common_misconception", ""),
                    json.dumps(
                        q_data.get("source_references", []), ensure_ascii=False
                    ),
                    graph_json,
                    q_data.get("validation_status", "valid"),
                    json.dumps(
                        q_data.get("validation_notes", []), ensure_ascii=False
                    ),
                    int(q_data.get("times_used", 0)),
                    q_data.get("created_at", now),
                ),
            )
        saved = self.get_question(q_data["question_id"], int(q_data["student_id"]))
        return saved if saved is not None else q_data

    def get_question(
        self, question_uid: str, student_id: int
    ) -> Optional[Dict[str, Any]]:
        """Retrieve a single question strictly owned by student_id."""
        with self.get_connection() as conn:
            row = conn.execute(
                "SELECT * FROM question_bank WHERE question_uid = ? AND student_id = ?",
                (question_uid, int(student_id)),
            ).fetchone()
        return self._row_to_question_dict(row) if row else None

    def get_questions_by_ids(
        self, question_uids: List[str], student_id: int
    ) -> List[Dict[str, Any]]:
        """Retrieve questions in exact requested order, strictly isolated to student_id."""
        if not question_uids:
            return []
        placeholders = ",".join("?" for _ in question_uids)
        params = [int(student_id)] + list(question_uids)
        with self.get_connection() as conn:
            rows = conn.execute(
                f"SELECT * FROM question_bank WHERE student_id = ? AND question_uid IN ({placeholders})",
                tuple(params),
            ).fetchall()
        by_id = {str(r["question_uid"]): self._row_to_question_dict(r) for r in rows}
        return [by_id[qid] for qid in question_uids if qid in by_id]

    def find_cached_questions(
        self,
        student_id: int,
        subject: str,
        topic_ids: Optional[List[str]] = None,
        question_types: Optional[List[str]] = None,
        difficulty_level: Optional[str] = None,
        exclude_question_uids: Optional[Set[str]] = None,
        limit: int = 50,
    ) -> List[Dict[str, Any]]:
        """Query valid cached questions for a student matching criteria, excluding seen IDs."""
        clauses: List[str] = [
            "student_id = ?",
            "subject = ?",
            "validation_status = 'valid'",
        ]
        params: List[Any] = [int(student_id), subject]

        if topic_ids:
            ph = ",".join("?" for _ in topic_ids)
            clauses.append(f"topic_id IN ({ph})")
            params.extend(topic_ids)

        if question_types:
            ph = ",".join("?" for _ in question_types)
            clauses.append(f"question_type IN ({ph})")
            params.extend(question_types)

        if difficulty_level and difficulty_level != "Automatically selected":
            clauses.append("difficulty_level = ?")
            params.append(difficulty_level)

        if exclude_question_uids:
            excl = sorted(exclude_question_uids)
            ph = ",".join("?" for _ in excl)
            clauses.append(f"question_uid NOT IN ({ph})")
            params.extend(excl)

        where_sql = " AND ".join(clauses)
        params.append(int(limit))
        with self.get_connection() as conn:
            rows = conn.execute(
                f"SELECT * FROM question_bank WHERE {where_sql} ORDER BY times_used ASC, created_at DESC LIMIT ?",
                tuple(params),
            ).fetchall()
        return [self._row_to_question_dict(r) for r in rows]

    def increment_question_usage(
        self, question_uids: List[str], student_id: int
    ) -> None:
        """Increment usage counter for questions assigned to an assessment."""
        if not question_uids:
            return
        placeholders = ",".join("?" for _ in question_uids)
        with self.get_connection() as conn:
            conn.execute(
                f"UPDATE question_bank SET times_used = times_used + 1 WHERE student_id = ? AND question_uid IN ({placeholders})",
                tuple([int(student_id)] + list(question_uids)),
            )

    def get_seen_diagnostic_question_ids(
        self, student_id: int, subject: str
    ) -> Set[str]:
        """Return question UIDs previously used in diagnostic assessments for this student/subject."""
        with self.get_connection() as conn:
            rows = conn.execute(
                """
                SELECT question_ids_json FROM assessments
                WHERE student_id = ? AND subject = ? AND mode = 'Diagnostic Assessment'
                """,
                (int(student_id), subject),
            ).fetchall()
        seen: Set[str] = set()
        for r in rows:
            for qid in json.loads(r["question_ids_json"] or "[]"):
                seen.add(str(qid))
        return seen

    def get_question_bank_stats(self, student_id: Optional[int] = None) -> Dict[str, Any]:
        """Return question cache counts for Developer Tools."""
        with self.get_connection() as conn:
            if student_id is not None:
                row = conn.execute(
                    """
                    SELECT
                        COUNT(*) AS total,
                        SUM(CASE WHEN validation_status = 'valid' THEN 1 ELSE 0 END) AS valid_cnt,
                        SUM(CASE WHEN validation_status = 'rejected' THEN 1 ELSE 0 END) AS rejected_cnt,
                        COALESCE(SUM(times_used), 0) AS total_uses
                    FROM question_bank WHERE student_id = ?
                    """,
                    (int(student_id),),
                ).fetchone()
            else:
                row = conn.execute(
                    """
                    SELECT
                        COUNT(*) AS total,
                        SUM(CASE WHEN validation_status = 'valid' THEN 1 ELSE 0 END) AS valid_cnt,
                        SUM(CASE WHEN validation_status = 'rejected' THEN 1 ELSE 0 END) AS rejected_cnt,
                        COALESCE(SUM(times_used), 0) AS total_uses
                    FROM question_bank
                    """
                ).fetchone()
        return {
            "total_questions": int(row["total"] or 0),
            "valid_questions": int(row["valid_cnt"] or 0),
            "rejected_questions": int(row["rejected_cnt"] or 0),
            "total_reuses": int(row["total_uses"] or 0),
        }

    @staticmethod
    def _row_to_assessment(row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "id": int(row["id"]),
            "student_id": int(row["student_id"]),
            "subject": str(row["subject"]),
            "mode": str(row["mode"]),
            "selected_units": json.loads(row["selected_units_json"] or "[]"),
            "selected_topics": json.loads(row["selected_topics_json"] or "[]"),
            "requested_question_count": int(row["requested_question_count"]),
            "difficulty_setting": str(row["difficulty_setting"]),
            "question_format": str(row["question_format"]),
            "time_limit_minutes": (
                int(row["time_limit_minutes"])
                if row["time_limit_minutes"] is not None
                else None
            ),
            "status": str(row["status"]),
            "current_question_index": int(row["current_question_index"] or 0),
            "elapsed_seconds": int(row["elapsed_seconds"] or 0),
            "question_ids": json.loads(row["question_ids_json"] or "[]"),
            "score_percentage": (
                float(row["score_percentage"])
                if row["score_percentage"] is not None
                else None
            ),
            "correct_count": int(row["correct_count"] or 0),
            "incorrect_count": int(row["incorrect_count"] or 0),
            "skipped_count": int(row["skipped_count"] or 0),
            "summary": json.loads(row["summary_json"] or "{}"),
            "recommendations": json.loads(row["recommendations_json"] or "[]"),
            "started_at": str(row["started_at"]),
            "paused_at": str(row["paused_at"] or ""),
            "completed_at": str(row["completed_at"] or ""),
            "updated_at": str(row["updated_at"]),
        }

    def create_assessment(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Insert a new assessment session without overwriting any previous assessment."""
        now = _utc_now_iso()
        with self.get_connection() as conn:
            cursor = conn.execute(
                """
                INSERT INTO assessments (
                    student_id, subject, mode, selected_units_json,
                    selected_topics_json, requested_question_count,
                    difficulty_setting, question_format, time_limit_minutes,
                    status, current_question_index, elapsed_seconds,
                    question_ids_json, started_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    int(data["student_id"]),
                    data["subject"],
                    data["mode"],
                    json.dumps(data.get("selected_units", []), ensure_ascii=False),
                    json.dumps(data.get("selected_topics", []), ensure_ascii=False),
                    int(data.get("requested_question_count", 10)),
                    data.get("difficulty_setting", "Automatically selected"),
                    data.get("question_format", "Mixed (Recommended)"),
                    data.get("time_limit_minutes"),
                    data.get("status", "in_progress"),
                    int(data.get("current_question_index", 0)),
                    int(data.get("elapsed_seconds", 0)),
                    json.dumps(data.get("question_ids", []), ensure_ascii=False),
                    now,
                    now,
                ),
            )
            aid = int(cursor.lastrowid)
        created = self.get_assessment(aid, int(data["student_id"]))
        if created is None:
            raise RuntimeError("Failed to create assessment record.")
        return created

    def get_assessment(
        self, assessment_id: int, student_id: int
    ) -> Optional[Dict[str, Any]]:
        """Fetch an assessment strictly owned by student_id."""
        with self.get_connection() as conn:
            row = conn.execute(
                "SELECT * FROM assessments WHERE id = ? AND student_id = ?",
                (int(assessment_id), int(student_id)),
            ).fetchone()
        return self._row_to_assessment(row) if row else None

    def list_assessments(
        self,
        student_id: int,
        subject: Optional[str] = None,
        status: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """List assessments for a student ordered newest first."""
        clauses: List[str] = ["student_id = ?"]
        params: List[Any] = [int(student_id)]
        if subject and subject != "All":
            clauses.append("subject = ?")
            params.append(subject)
        if status and status != "All":
            clauses.append("status = ?")
            params.append(status)
        where_sql = " AND ".join(clauses)
        with self.get_connection() as conn:
            rows = conn.execute(
                f"SELECT * FROM assessments WHERE {where_sql} ORDER BY started_at DESC, id DESC",
                tuple(params),
            ).fetchall()
        return [self._row_to_assessment(r) for r in rows]

    def update_assessment_state(
        self,
        assessment_id: int,
        student_id: int,
        updates: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        """Update progress, pause/resume state, or final results for an assessment."""
        existing = self.get_assessment(assessment_id, student_id)
        if existing is None:
            return None

        merged = dict(existing)
        merged.update(updates)
        now = _utc_now_iso()
        with self.get_connection() as conn:
            conn.execute(
                """
                UPDATE assessments
                SET status = ?,
                    current_question_index = ?,
                    elapsed_seconds = ?,
                    question_ids_json = ?,
                    score_percentage = ?,
                    correct_count = ?,
                    incorrect_count = ?,
                    skipped_count = ?,
                    summary_json = ?,
                    recommendations_json = ?,
                    paused_at = ?,
                    completed_at = ?,
                    updated_at = ?
                WHERE id = ? AND student_id = ?
                """,
                (
                    merged["status"],
                    int(merged["current_question_index"]),
                    int(merged["elapsed_seconds"]),
                    json.dumps(merged["question_ids"], ensure_ascii=False),
                    merged["score_percentage"],
                    int(merged["correct_count"]),
                    int(merged["incorrect_count"]),
                    int(merged["skipped_count"]),
                    json.dumps(merged.get("summary", {}), ensure_ascii=False),
                    json.dumps(merged.get("recommendations", []), ensure_ascii=False),
                    merged.get("paused_at", ""),
                    merged.get("completed_at", ""),
                    now,
                    int(assessment_id),
                    int(student_id),
                ),
            )
        return self.get_assessment(assessment_id, student_id)

    @staticmethod
    def _row_to_answer(row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "id": int(row["id"]),
            "assessment_id": int(row["assessment_id"]),
            "student_id": int(row["student_id"]),
            "question_id": str(row["question_uid"]),
            "student_answer": str(row["student_answer"] or ""),
            "correct_answer": str(row["correct_answer"] or ""),
            "is_correct": bool(row["is_correct"]),
            "is_skipped": bool(row["is_skipped"]),
            "partial_credit": float(row["partial_credit"] or 0.0),
            "attempt_count": int(row["attempt_count"] or 1),
            "independent_correct": bool(row["independent_correct"]),
            "hint_used": bool(row["hint_used"]),
            "time_taken_seconds": float(row["time_taken_seconds"] or 0.0),
            "topic_id": str(row["topic_id"] or ""),
            "difficulty_level": str(row["difficulty_level"] or "Intermediate"),
            "evaluation_method": str(row["evaluation_method"] or "deterministic"),
            "evaluation_confidence": float(row["evaluation_confidence"] or 1.0),
            "needs_review": bool(row["needs_review"]),
            "feedback": str(row["feedback"] or ""),
            "detected_error_hint": str(row["detected_error_hint"] or ""),
            "submitted_at": str(row["submitted_at"]),
        }

    def get_assessment_answer(
        self, assessment_id: int, student_id: int, question_uid: str
    ) -> Optional[Dict[str, Any]]:
        """Retrieve a submitted answer for a specific question in an assessment."""
        with self.get_connection() as conn:
            row = conn.execute(
                """
                SELECT * FROM assessment_answers
                WHERE assessment_id = ? AND student_id = ? AND question_uid = ?
                """,
                (int(assessment_id), int(student_id), question_uid),
            ).fetchone()
        return self._row_to_answer(row) if row else None

    def list_assessment_answers(
        self, assessment_id: int, student_id: int
    ) -> List[Dict[str, Any]]:
        """Return all submitted/skipped answers for an assessment."""
        with self.get_connection() as conn:
            rows = conn.execute(
                """
                SELECT * FROM assessment_answers
                WHERE assessment_id = ? AND student_id = ?
                ORDER BY id ASC
                """,
                (int(assessment_id), int(student_id)),
            ).fetchall()
        return [self._row_to_answer(r) for r in rows]

    def save_assessment_answer_and_attempt(
        self,
        answer_data: Dict[str, Any],
        is_retry: bool = False,
    ) -> Dict[str, Any]:
        """Persist canonical answer state and append an immutable attempt log entry."""
        now = _utc_now_iso()
        aid = int(answer_data["assessment_id"])
        sid = int(answer_data["student_id"])
        qid = str(answer_data["question_id"])

        with self.get_connection() as conn:
            conn.execute(
                """
                INSERT INTO assessment_answers (
                    assessment_id, student_id, question_uid, student_answer,
                    correct_answer, is_correct, is_skipped, partial_credit,
                    attempt_count, independent_correct, hint_used,
                    time_taken_seconds, topic_id, difficulty_level,
                    evaluation_method, evaluation_confidence, needs_review,
                    feedback, detected_error_hint, submitted_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(assessment_id, question_uid)
                DO UPDATE SET
                    student_answer = excluded.student_answer,
                    is_correct = excluded.is_correct,
                    is_skipped = excluded.is_skipped,
                    partial_credit = excluded.partial_credit,
                    attempt_count = excluded.attempt_count,
                    independent_correct = excluded.independent_correct,
                    hint_used = excluded.hint_used,
                    time_taken_seconds = excluded.time_taken_seconds,
                    evaluation_method = excluded.evaluation_method,
                    evaluation_confidence = excluded.evaluation_confidence,
                    needs_review = excluded.needs_review,
                    feedback = excluded.feedback,
                    detected_error_hint = excluded.detected_error_hint,
                    submitted_at = excluded.submitted_at
                """,
                (
                    aid,
                    sid,
                    qid,
                    answer_data.get("student_answer", ""),
                    answer_data.get("correct_answer", ""),
                    1 if answer_data.get("is_correct") else 0,
                    1 if answer_data.get("is_skipped") else 0,
                    float(answer_data.get("partial_credit", 0.0)),
                    int(answer_data.get("attempt_count", 1)),
                    1 if answer_data.get("independent_correct") else 0,
                    1 if answer_data.get("hint_used") else 0,
                    float(answer_data.get("time_taken_seconds", 0.0)),
                    answer_data.get("topic_id", ""),
                    answer_data.get("difficulty_level", "Intermediate"),
                    answer_data.get("evaluation_method", "deterministic"),
                    float(answer_data.get("evaluation_confidence", 1.0)),
                    1 if answer_data.get("needs_review") else 0,
                    answer_data.get("feedback", ""),
                    answer_data.get("detected_error_hint", ""),
                    now,
                ),
            )
            if not answer_data.get("is_skipped"):
                conn.execute(
                    """
                    INSERT INTO assessment_attempts (
                        assessment_id, student_id, question_uid, attempt_number,
                        student_answer, is_correct, partial_credit, hint_used,
                        is_retry, time_taken_seconds, evaluation_method,
                        evaluation_confidence, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        aid,
                        sid,
                        qid,
                        int(answer_data.get("attempt_count", 1)),
                        answer_data.get("student_answer", ""),
                        1 if answer_data.get("is_correct") else 0,
                        float(answer_data.get("partial_credit", 0.0)),
                        1 if answer_data.get("hint_used") else 0,
                        1 if is_retry else 0,
                        float(answer_data.get("time_taken_seconds", 0.0)),
                        answer_data.get("evaluation_method", "deterministic"),
                        float(answer_data.get("evaluation_confidence", 1.0)),
                        now,
                    ),
                )

        saved = self.get_assessment_answer(aid, sid, qid)
        return saved if saved is not None else answer_data

    def list_assessment_attempts(
        self, assessment_id: int, student_id: int
    ) -> List[Dict[str, Any]]:
        """List all individual attempt logs for an assessment."""
        with self.get_connection() as conn:
            rows = conn.execute(
                """
                SELECT * FROM assessment_attempts
                WHERE assessment_id = ? AND student_id = ?
                ORDER BY id ASC
                """,
                (int(assessment_id), int(student_id)),
            ).fetchall()
        return [dict(r) for r in rows]

    def save_topic_mastery_records(
        self,
        records: List[Dict[str, Any]],
        assessment_id: Optional[int] = None,
    ) -> None:
        """Upsert topic-level mastery estimates for a student and subject."""
        now = _utc_now_iso()
        with self.get_connection() as conn:
            for rec in records:
                conn.execute(
                    """
                    INSERT INTO topic_mastery (
                        student_id, subject, unit_id, unit_name, topic_id,
                        topic_name, mastery_percentage, mastery_category,
                        independent_correct, independent_attempted,
                        hinted_correct, retry_correct, total_attempted,
                        weighted_score, last_assessment_id, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(student_id, subject, topic_id)
                    DO UPDATE SET
                        unit_id = excluded.unit_id,
                        unit_name = excluded.unit_name,
                        topic_name = excluded.topic_name,
                        mastery_percentage = excluded.mastery_percentage,
                        mastery_category = excluded.mastery_category,
                        independent_correct = excluded.independent_correct,
                        independent_attempted = excluded.independent_attempted,
                        hinted_correct = excluded.hinted_correct,
                        retry_correct = excluded.retry_correct,
                        total_attempted = excluded.total_attempted,
                        weighted_score = excluded.weighted_score,
                        last_assessment_id = excluded.last_assessment_id,
                        updated_at = excluded.updated_at
                    """,
                    (
                        int(rec["student_id"]),
                        rec["subject"],
                        rec.get("unit_id", ""),
                        rec.get("unit_name", ""),
                        rec["topic_id"],
                        rec.get("topic_name", ""),
                        rec.get("mastery_percentage"),
                        rec.get("mastery_category", "Not Assessed"),
                        int(rec.get("independent_correct", 0)),
                        int(rec.get("independent_attempted", 0)),
                        int(rec.get("hinted_correct", 0)),
                        int(rec.get("retry_correct", 0)),
                        int(rec.get("total_attempted", 0)),
                        float(rec.get("weighted_score", 0.0)),
                        assessment_id,
                        now,
                    ),
                )

    def list_topic_mastery(
        self, student_id: int, subject: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """List stored topic mastery estimates for a student (optionally filtered by subject)."""
        with self.get_connection() as conn:
            if subject and subject != "All":
                rows = conn.execute(
                    "SELECT * FROM topic_mastery WHERE student_id = ? AND subject = ? ORDER BY unit_name ASC, topic_name ASC",
                    (int(student_id), subject),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM topic_mastery WHERE student_id = ? ORDER BY subject ASC, topic_name ASC",
                    (int(student_id),),
                ).fetchall()
        return [dict(r) for r in rows]

    def save_mistake_analyses(
        self, assessment_id: int, student_id: int, mistakes: List[Dict[str, Any]]
    ) -> None:
        """Persist mistake classifications for a completed assessment."""
        now = _utc_now_iso()
        with self.get_connection() as conn:
            conn.execute(
                "DELETE FROM mistake_analyses WHERE assessment_id = ? AND student_id = ?",
                (int(assessment_id), int(student_id)),
            )
            for item in mistakes:
                conn.execute(
                    """
                    INSERT INTO mistake_analyses (
                        assessment_id, student_id, question_uid, topic_id,
                        topic_name, mistake_category, evidence_basis,
                        explanation, relevant_concept, recommended_action, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        int(assessment_id),
                        int(student_id),
                        str(item["question_id"]),
                        str(item.get("topic_id", "")),
                        str(item.get("topic_name", "")),
                        str(item.get("mistake_category", "Insufficient evidence to classify")),
                        str(item.get("evidence_basis", "single_response_limited")),
                        str(item.get("explanation", "")),
                        str(item.get("relevant_concept", "")),
                        str(item.get("recommended_action", "")),
                        now,
                    ),
                )

    def list_mistake_analyses(
        self, assessment_id: int, student_id: int
    ) -> List[Dict[str, Any]]:
        """Return persisted mistake classifications for an assessment."""
        with self.get_connection() as conn:
            rows = conn.execute(
                """
                SELECT * FROM mistake_analyses
                WHERE assessment_id = ? AND student_id = ?
                ORDER BY id ASC
                """,
                (int(assessment_id), int(student_id)),
            ).fetchall()
        return [
            {
                "question_id": str(r["question_uid"]),
                "topic_id": str(r["topic_id"]),
                "topic_name": str(r["topic_name"]),
                "mistake_category": str(r["mistake_category"]),
                "evidence_basis": str(r["evidence_basis"]),
                "explanation": str(r["explanation"]),
                "relevant_concept": str(r["relevant_concept"]),
                "recommended_action": str(r["recommended_action"]),
                "created_at": str(r["created_at"]),
            }
            for r in rows
        ]

    def log_question_generation(
        self,
        student_id: int,
        subject: str,
        status: str,
        requested_count: int = 0,
        valid_count: int = 0,
        rejected_count: int = 0,
        error_message: str = "",
        batch_key: str = "",
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Record question generation outcomes and validation rejections for Developer Tools."""
        with self.get_connection() as conn:
            conn.execute(
                """
                INSERT INTO question_generation_logs (
                    student_id, subject, batch_key, status, requested_count,
                    valid_count, rejected_count, error_message, details_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    int(student_id),
                    subject,
                    batch_key,
                    status,
                    int(requested_count),
                    int(valid_count),
                    int(rejected_count),
                    error_message,
                    json.dumps(details or {}, ensure_ascii=False),
                    _utc_now_iso(),
                ),
            )

    def list_question_generation_logs(
        self, student_id: Optional[int] = None, limit: int = 30
    ) -> List[Dict[str, Any]]:
        """List recent question generation logs for Developer Tools."""
        with self.get_connection() as conn:
            if student_id is not None:
                rows = conn.execute(
                    "SELECT * FROM question_generation_logs WHERE student_id = ? ORDER BY id DESC LIMIT ?",
                    (int(student_id), int(limit)),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM question_generation_logs ORDER BY id DESC LIMIT ?",
                    (int(limit),),
                ).fetchall()
        out = []
        for r in rows:
            item = dict(r)
            item["details"] = json.loads(item.pop("details_json", "{}") or "{}")
            out.append(item)
        return out

    def save_assessment_gen_checkpoint(
        self,
        student_id: int,
        subject: str,
        plan_fingerprint: str,
        batch_index: int,
        question_ids: List[str],
    ) -> None:
        """Persist completed question-generation batch IDs for resumable generation."""
        with self.get_connection() as conn:
            conn.execute(
                """
                INSERT INTO assessment_generation_checkpoints (
                    student_id, subject, plan_fingerprint, batch_index,
                    question_ids_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(student_id, subject, plan_fingerprint, batch_index)
                DO UPDATE SET question_ids_json = excluded.question_ids_json,
                              created_at = excluded.created_at
                """,
                (
                    int(student_id),
                    subject,
                    plan_fingerprint,
                    int(batch_index),
                    json.dumps(question_ids, ensure_ascii=False),
                    _utc_now_iso(),
                ),
            )

    def get_assessment_gen_checkpoints(
        self, student_id: int, subject: str, plan_fingerprint: str
    ) -> Dict[int, List[str]]:
        """Retrieve completed question-generation batch checkpoints."""
        with self.get_connection() as conn:
            rows = conn.execute(
                """
                SELECT batch_index, question_ids_json
                FROM assessment_generation_checkpoints
                WHERE student_id = ? AND subject = ? AND plan_fingerprint = ?
                ORDER BY batch_index ASC
                """,
                (int(student_id), subject, plan_fingerprint),
            ).fetchall()
        return {
            int(r["batch_index"]): json.loads(r["question_ids_json"] or "[]")
            for r in rows
        }

    def clear_assessment_gen_checkpoints(self, student_id: int, subject: str) -> None:
        """Clear generation checkpoints once an assessment is created."""
        with self.get_connection() as conn:
            conn.execute(
                "DELETE FROM assessment_generation_checkpoints WHERE student_id = ? AND subject = ?",
                (int(student_id), subject),
            )

    # ------------------------------------------------------------------
    # Phase 4: Interactive AI Tutor Sessions, Messages & Learning Evidence
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_tutor_session(row: sqlite3.Row) -> Dict[str, Any]:
        active_q_raw = row["active_question_json"] or ""
        try:
            active_q = json.loads(active_q_raw) if active_q_raw else None
        except json.JSONDecodeError:
            active_q = None
        return {
            "id": int(row["id"]),
            "student_id": int(row["student_id"]),
            "subject": str(row["subject"]),
            "unit_id": str(row["unit_id"] or ""),
            "unit_name": str(row["unit_name"] or ""),
            "topic_id": str(row["topic_id"]),
            "topic_name": str(row["topic_name"]),
            "current_objective": str(row["current_objective"] or ""),
            "teaching_stage": str(row["teaching_stage"] or "TOPIC_SELECTED"),
            "session_status": str(row["session_status"] or "active"),
            "strategies_attempted": json.loads(row["strategies_attempted_json"] or "[]"),
            "concepts_covered": json.loads(row["concepts_covered_json"] or "[]"),
            "compact_summary": str(row["compact_summary"] or ""),
            "recommended_next_action": str(row["recommended_next_action"] or ""),
            "active_question": active_q,
            "active_hint_level": int(row["active_hint_level"] or 0),
            "solution_revealed": bool(row["solution_revealed"]),
            "total_hints_used": int(row["total_hints_used"] or 0),
            "study_seconds": int(row["study_seconds"] or 0),
            "break_started_at": str(row["break_started_at"] or ""),
            "break_duration_minutes": int(row["break_duration_minutes"] or 10),
            "started_at": str(row["started_at"]),
            "updated_at": str(row["updated_at"]),
            "completed_at": str(row["completed_at"] or ""),
        }

    def create_tutor_session(
        self,
        student_id: int,
        subject: str,
        unit_id: str,
        unit_name: str,
        topic_id: str,
        topic_name: str,
        current_objective: str = "",
        teaching_stage: str = "TOPIC_SELECTED",
        break_duration_minutes: int = 10,
    ) -> Dict[str, Any]:
        """Create and persist a new learning session owned strictly by student_id."""
        now = _utc_now_iso()
        with self.get_connection() as conn:
            cursor = conn.execute(
                """
                INSERT INTO tutor_sessions (
                    student_id, subject, unit_id, unit_name, topic_id, topic_name,
                    current_objective, teaching_stage, session_status,
                    strategies_attempted_json, concepts_covered_json, compact_summary,
                    recommended_next_action, active_question_json, active_hint_level,
                    solution_revealed, total_hints_used, study_seconds,
                    break_started_at, break_duration_minutes, started_at, updated_at, completed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'active', '[]', '[]', '', '', '', 0, 0, 0, 0, '', ?, ?, ?, '')
                """,
                (
                    int(student_id),
                    subject,
                    unit_id,
                    unit_name,
                    topic_id,
                    topic_name,
                    current_objective,
                    teaching_stage,
                    int(break_duration_minutes),
                    now,
                    now,
                ),
            )
            sid = int(cursor.lastrowid)
        sess = self.get_tutor_session(sid, student_id)
        assert sess is not None
        return sess

    def get_tutor_session(
        self, session_id: int, student_id: int
    ) -> Optional[Dict[str, Any]]:
        """Fetch a tutor session strictly scoped to student_id."""
        with self.get_connection() as conn:
            row = conn.execute(
                "SELECT * FROM tutor_sessions WHERE id = ? AND student_id = ?",
                (int(session_id), int(student_id)),
            ).fetchone()
        return self._row_to_tutor_session(row) if row else None

    def list_tutor_sessions(
        self,
        student_id: int,
        subject: Optional[str] = None,
        status: Optional[str] = None,
        limit: int = 25,
    ) -> List[Dict[str, Any]]:
        """List tutor sessions for student_id ordered by most recently updated."""
        clauses = ["student_id = ?"]
        params: List[Any] = [int(student_id)]
        if subject:
            clauses.append("subject = ?")
            params.append(subject)
        if status:
            clauses.append("session_status = ?")
            params.append(status)
        params.append(int(limit))
        with self.get_connection() as conn:
            rows = conn.execute(
                f"SELECT * FROM tutor_sessions WHERE {' AND '.join(clauses)} "
                "ORDER BY updated_at DESC, id DESC LIMIT ?",
                tuple(params),
            ).fetchall()
        return [self._row_to_tutor_session(r) for r in rows]

    def find_resumable_tutor_session(
        self,
        student_id: int,
        subject: Optional[str] = None,
        topic_id: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Return the latest non-completed tutor session for student_id (optionally filtered)."""
        clauses = ["student_id = ?", "session_status IN ('active', 'paused', 'on_break')"]
        params: List[Any] = [int(student_id)]
        if subject:
            clauses.append("subject = ?")
            params.append(subject)
        if topic_id:
            clauses.append("topic_id = ?")
            params.append(topic_id)
        with self.get_connection() as conn:
            row = conn.execute(
                f"SELECT * FROM tutor_sessions WHERE {' AND '.join(clauses)} "
                "ORDER BY updated_at DESC, id DESC LIMIT 1",
                tuple(params),
            ).fetchone()
        return self._row_to_tutor_session(row) if row else None

    def update_tutor_session(
        self,
        session_id: int,
        student_id: int,
        **fields: Any,
    ) -> Optional[Dict[str, Any]]:
        """Update allowed fields on a tutor session owned by student_id."""
        column_map = {
            "current_objective": "current_objective",
            "teaching_stage": "teaching_stage",
            "session_status": "session_status",
            "compact_summary": "compact_summary",
            "recommended_next_action": "recommended_next_action",
            "active_hint_level": "active_hint_level",
            "solution_revealed": "solution_revealed",
            "total_hints_used": "total_hints_used",
            "study_seconds": "study_seconds",
            "break_started_at": "break_started_at",
            "break_duration_minutes": "break_duration_minutes",
            "completed_at": "completed_at",
        }
        json_map = {
            "strategies_attempted": "strategies_attempted_json",
            "concepts_covered": "concepts_covered_json",
            "active_question": "active_question_json",
        }
        sets: List[str] = []
        params: List[Any] = []
        for k, v in fields.items():
            if k in column_map:
                col = column_map[k]
                if k == "solution_revealed":
                    v = 1 if v else 0
                sets.append(f"{col} = ?")
                params.append(v)
            elif k in json_map:
                col = json_map[k]
                sets.append(f"{col} = ?")
                if v is None:
                    params.append("")
                else:
                    params.append(json.dumps(v, ensure_ascii=False))
        if not sets:
            return self.get_tutor_session(session_id, student_id)
        sets.append("updated_at = ?")
        params.append(_utc_now_iso())
        params.extend([int(session_id), int(student_id)])
        with self.get_connection() as conn:
            conn.execute(
                f"UPDATE tutor_sessions SET {', '.join(sets)} WHERE id = ? AND student_id = ?",
                tuple(params),
            )
        return self.get_tutor_session(session_id, student_id)

    def add_tutor_message(
        self,
        session_id: int,
        student_id: int,
        role: str,
        content: str,
        message_type: str = "concept_explanation",
        teaching_stage: str = "",
        teaching_strategy: str = "",
        structured_payload: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Append a chronological message to a tutor session."""
        now = _utc_now_iso()
        s_json = json.dumps(structured_payload or {}, ensure_ascii=False)
        with self.get_connection() as conn:
            cursor = conn.execute(
                """
                INSERT INTO tutor_messages (
                    session_id, student_id, role, message_type,
                    teaching_stage, teaching_strategy, content, structured_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    int(session_id),
                    int(student_id),
                    role,
                    message_type,
                    teaching_stage,
                    teaching_strategy,
                    content,
                    s_json,
                    now,
                ),
            )
            msg_id = int(cursor.lastrowid)
        return {
            "id": msg_id,
            "session_id": int(session_id),
            "student_id": int(student_id),
            "role": role,
            "message_type": message_type,
            "teaching_stage": teaching_stage,
            "teaching_strategy": teaching_strategy,
            "content": content,
            "structured": structured_payload or {},
            "created_at": now,
        }

    def list_tutor_messages(
        self, session_id: int, student_id: int
    ) -> List[Dict[str, Any]]:
        """Return chronological message history for session_id owned by student_id."""
        with self.get_connection() as conn:
            rows = conn.execute(
                """
                SELECT * FROM tutor_messages
                WHERE session_id = ? AND student_id = ?
                ORDER BY id ASC
                """,
                (int(session_id), int(student_id)),
            ).fetchall()
        results: List[Dict[str, Any]] = []
        for r in rows:
            try:
                structured = json.loads(r["structured_json"] or "{}")
            except json.JSONDecodeError:
                structured = {}
            results.append(
                {
                    "id": int(r["id"]),
                    "session_id": int(r["session_id"]),
                    "student_id": int(r["student_id"]),
                    "role": str(r["role"]),
                    "message_type": str(r["message_type"]),
                    "teaching_stage": str(r["teaching_stage"] or ""),
                    "teaching_strategy": str(r["teaching_strategy"] or ""),
                    "content": str(r["content"] or ""),
                    "structured": structured,
                    "created_at": str(r["created_at"]),
                }
            )
        return results

    def record_learning_evidence(
        self,
        student_id: int,
        session_id: int,
        subject: str,
        unit_id: str,
        topic_id: str,
        topic_name: str,
        question_id: str,
        question_text: str,
        question_type: str,
        student_answer: str,
        correct_answer: str,
        is_correct: bool,
        independent_correct: bool,
        hint_used: bool = False,
        solution_viewed: bool = False,
        attempt_number: int = 1,
        evaluation_method: str = "deterministic",
        misconception_note: str = "",
    ) -> Dict[str, Any]:
        """Persist one learning-session practice evidence record for Phase 4 & future Phase 5."""
        now = _utc_now_iso()
        with self.get_connection() as conn:
            cursor = conn.execute(
                """
                INSERT INTO learning_evidence (
                    student_id, session_id, subject, unit_id, topic_id, topic_name,
                    question_id, question_text, question_type, student_answer, correct_answer,
                    is_correct, independent_correct, hint_used, solution_viewed,
                    attempt_number, evaluation_method, misconception_note, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    int(student_id),
                    int(session_id),
                    subject,
                    unit_id,
                    topic_id,
                    topic_name,
                    question_id,
                    question_text,
                    question_type,
                    student_answer,
                    correct_answer,
                    1 if is_correct else 0,
                    1 if independent_correct else 0,
                    1 if hint_used else 0,
                    1 if solution_viewed else 0,
                    int(attempt_number),
                    evaluation_method,
                    misconception_note,
                    now,
                ),
            )
            ev_id = int(cursor.lastrowid)
        return {
            "id": ev_id,
            "student_id": int(student_id),
            "session_id": int(session_id),
            "subject": subject,
            "unit_id": unit_id,
            "topic_id": topic_id,
            "topic_name": topic_name,
            "question_id": question_id,
            "question_text": question_text,
            "question_type": question_type,
            "student_answer": student_answer,
            "correct_answer": correct_answer,
            "is_correct": bool(is_correct),
            "independent_correct": bool(independent_correct),
            "hint_used": bool(hint_used),
            "solution_viewed": bool(solution_viewed),
            "attempt_number": int(attempt_number),
            "evaluation_method": evaluation_method,
            "misconception_note": misconception_note,
            "created_at": now,
        }

    def list_learning_evidence(
        self,
        student_id: int,
        session_id: Optional[int] = None,
        subject: Optional[str] = None,
        topic_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """List learning evidence strictly isolated to student_id."""
        clauses = ["student_id = ?"]
        params: List[Any] = [int(student_id)]
        if session_id is not None:
            clauses.append("session_id = ?")
            params.append(int(session_id))
        if subject:
            clauses.append("subject = ?")
            params.append(subject)
        if topic_id:
            clauses.append("topic_id = ?")
            params.append(topic_id)
        with self.get_connection() as conn:
            rows = conn.execute(
                f"SELECT * FROM learning_evidence WHERE {' AND '.join(clauses)} ORDER BY id ASC",
                tuple(params),
            ).fetchall()
        return [
            {
                "id": int(r["id"]),
                "student_id": int(r["student_id"]),
                "session_id": int(r["session_id"]),
                "subject": str(r["subject"]),
                "unit_id": str(r["unit_id"] or ""),
                "topic_id": str(r["topic_id"]),
                "topic_name": str(r["topic_name"]),
                "question_id": str(r["question_id"] or ""),
                "question_text": str(r["question_text"] or ""),
                "question_type": str(r["question_type"] or ""),
                "student_answer": str(r["student_answer"] or ""),
                "correct_answer": str(r["correct_answer"] or ""),
                "is_correct": bool(r["is_correct"]),
                "independent_correct": bool(r["independent_correct"]),
                "hint_used": bool(r["hint_used"]),
                "solution_viewed": bool(r["solution_viewed"]),
                "attempt_number": int(r["attempt_number"] or 1),
                "evaluation_method": str(r["evaluation_method"] or ""),
                "misconception_note": str(r["misconception_note"] or ""),
                "created_at": str(r["created_at"]),
            }
            for r in rows
        ]

    def has_active_diagnostic_assessment(self, student_id: int) -> bool:
        """Return True if the student currently has an in-progress Diagnostic Assessment."""
        with self.get_connection() as conn:
            row = conn.execute(
                """
                SELECT COUNT(*) AS cnt FROM assessments
                WHERE student_id = ? AND mode = 'Diagnostic Assessment'
                  AND status IN ('in_progress', 'paused')
                """,
                (int(student_id),),
            ).fetchone()
        return int(row["cnt"] or 0) > 0
