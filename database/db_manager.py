"""SQLite persistence layer for student profiles and study materials."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from config import (
    DATABASE_PATH,
    STATUS_FAILED,
    STATUS_PENDING,
    STATUS_PENDING_OCR,
    STATUS_PROCESSED,
)


def _utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class DatabaseManager:
    """Manages SQLite connections, schema initialization, and parameterized CRUD queries."""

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

    def initialize_database(self) -> None:
        """Create required tables and indexes if they do not exist."""
        with self.get_connection() as conn:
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
                    learning_goals, onboarding_completed, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                    now,
                    int(student_id),
                ),
            )
        return self.get_student(student_id)

    def delete_student(self, student_id: int) -> bool:
        """Delete a student profile and cascade-delete associated documents in SQLite."""
        with self.get_connection() as conn:
            cursor = conn.execute(
                "DELETE FROM students WHERE id = ?",
                (int(student_id),),
            )
            return cursor.rowcount > 0

    # ------------------------------------------------------------------
    # Document CRUD (strictly scoped by student_id)
    # ------------------------------------------------------------------

    def create_document(self, doc_data: Dict[str, Any]) -> Dict[str, Any]:
        """Insert a document metadata and extraction record."""
        now = _utc_now_iso()
        with self.get_connection() as conn:
            cursor = conn.execute(
                """
                INSERT INTO documents (
                    student_id, original_filename, stored_filename, file_path,
                    extracted_path, file_extension, file_size, content_hash,
                    subject, unit_chapter, material_type, description,
                    page_count, processing_status, status_message, requires_ocr,
                    extracted_text, extracted_pages_json, upload_date, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                    1 if doc_data.get("requires_ocr", False) else 0,
                    doc_data.get("extracted_text", ""),
                    json.dumps(
                        doc_data.get("extracted_pages", []), ensure_ascii=False
                    ),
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
        with self.get_connection() as conn:
            cursor = conn.execute(
                """
                UPDATE documents
                SET subject = ?,
                    unit_chapter = ?,
                    material_type = ?,
                    description = ?,
                    updated_at = ?
                WHERE id = ? AND student_id = ?
                """,
                (
                    subject,
                    unit_chapter,
                    material_type,
                    description,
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
        """Compute aggregate counts and per-subject totals for a student."""
        with self.get_connection() as conn:
            rows = conn.execute(
                """
                SELECT subject, processing_status, COUNT(*) AS cnt
                FROM documents
                WHERE student_id = ?
                GROUP BY subject, processing_status
                """,
                (int(student_id),),
            ).fetchall()

        total = 0
        processed = 0
        pending = 0
        pending_ocr = 0
        failed = 0
        by_subject: Dict[str, int] = {}

        for row in rows:
            cnt = int(row["cnt"])
            subj = str(row["subject"])
            status = str(row["processing_status"])
            total += cnt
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

        return {
            "total_documents": total,
            "processed_documents": processed,
            "pending_documents": pending,
            "pending_ocr_documents": pending_ocr,
            "failed_documents": failed,
            "counts_by_subject": by_subject,
        }
