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

            # Non-destructive migrations for Phase 2 columns on existing Phase 1 tables
            self._run_migrations(conn)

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
                    model TEXT NOT NULL,
                    response_json TEXT NOT NULL,
                    prompt_tokens INTEGER NOT NULL DEFAULT 0,
                    completion_tokens INTEGER NOT NULL DEFAULT 0,
                    total_tokens INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS llm_usage_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    model TEXT NOT NULL,
                    operation TEXT NOT NULL,
                    prompt_tokens INTEGER NOT NULL DEFAULT 0,
                    completion_tokens INTEGER NOT NULL DEFAULT 0,
                    total_tokens INTEGER NOT NULL DEFAULT 0,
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
    ) -> None:
        """Cache a validated LLM JSON response."""
        now = _utc_now_iso()
        with self.get_connection() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO llm_cache (
                    cache_key, model, response_json,
                    prompt_tokens, completion_tokens, total_tokens, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    cache_key,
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
    ) -> None:
        """Record LLM request and token usage metrics."""
        with self.get_connection() as conn:
            conn.execute(
                """
                INSERT INTO llm_usage_log (
                    model, operation, prompt_tokens, completion_tokens,
                    total_tokens, cached, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    model,
                    operation,
                    int(prompt_tokens),
                    int(completion_tokens),
                    int(total_tokens),
                    1 if cached else 0,
                    _utc_now_iso(),
                ),
            )

    def get_llm_usage_summary(self) -> Dict[str, Any]:
        """Return aggregate LLM API usage and cache hit metrics."""
        with self.get_connection() as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_calls,
                    SUM(CASE WHEN cached = 1 THEN 1 ELSE 0 END) AS cache_hits,
                    COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens,
                    COALESCE(SUM(completion_tokens), 0) AS completion_tokens,
                    COALESCE(SUM(total_tokens), 0) AS total_tokens
                FROM llm_usage_log
                """
            ).fetchone()
        return {
            "total_calls": int(row["total_calls"] or 0),
            "cache_hits": int(row["cache_hits"] or 0),
            "prompt_tokens": int(row["prompt_tokens"] or 0),
            "completion_tokens": int(row["completion_tokens"] or 0),
            "total_tokens": int(row["total_tokens"] or 0),
        }
