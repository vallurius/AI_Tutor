"""Secure file handling, sanitization, hashing, and storage helpers."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import uuid
from pathlib import Path
from typing import Any, Dict, Optional, Tuple


class SecurityPathError(ValueError):
    """Raised when a file path attempts to escape its permitted storage directory."""


def sanitize_filename(filename: str, max_length: int = 120) -> str:
    """Sanitize an uploaded filename to prevent path traversal and invalid characters."""
    # Extract basename safely across POSIX and Windows path separators
    cleaned = filename.replace("\\", "/").split("/")[-1]
    cleaned = cleaned.replace("\x00", "").strip()

    raw_path = Path(cleaned)
    if cleaned.startswith(".") and not raw_path.suffix and cleaned.count(".") == 1:
        stem = ""
        ext = cleaned.lower()
    else:
        ext = raw_path.suffix.lower()
        stem = raw_path.stem

    # Strip leading dots and replace unsafe chars with underscores
    stem = stem.lstrip(".")
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem)
    stem = re.sub(r"_+", "_", stem).strip("._-")

    if not stem:
        stem = "document"

    # Keep only safe extension characters
    ext = re.sub(r"[^a-z0-9.]", "", ext)

    max_stem_len = max(1, max_length - len(ext))
    stem = stem[:max_stem_len]
    return f"{stem}{ext}"


def compute_sha256(data: bytes) -> str:
    """Compute SHA-256 hex digest for raw file content."""
    return hashlib.sha256(data).hexdigest()


def format_file_size(num_bytes: int) -> str:
    """Convert a byte count to a readable human string."""
    if num_bytes < 0:
        return "0 B"
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024.0 or unit == "GB":
            if unit == "B":
                return f"{int(size)} {unit}"
            return f"{size:.1f} {unit}"
        size /= 1024.0
    return f"{num_bytes} B"


def safe_resolve_path(target_path: Path, allowed_root: Path) -> Path:
    """Resolve target_path and guarantee it resides within allowed_root."""
    resolved_root = allowed_root.resolve()
    resolved_target = target_path.resolve()
    try:
        resolved_target.relative_to(resolved_root)
    except ValueError as exc:
        raise SecurityPathError(
            "Access denied: file path is outside the allowed storage directory."
        ) from exc
    return resolved_target


def _validate_student_id(student_id: int) -> int:
    if not isinstance(student_id, int) or student_id <= 0:
        raise ValueError("Student ID must be a positive integer.")
    return student_id


def get_student_upload_dir(base_upload_dir: Path, student_id: int) -> Path:
    """Return and ensure the isolated upload directory for a specific student."""
    sid = _validate_student_id(student_id)
    student_dir = safe_resolve_path(base_upload_dir / f"student_{sid}", base_upload_dir)
    student_dir.mkdir(parents=True, exist_ok=True)
    return student_dir


def get_student_extracted_dir(base_extracted_dir: Path, student_id: int) -> Path:
    """Return and ensure the isolated extracted-text directory for a specific student."""
    sid = _validate_student_id(student_id)
    student_dir = safe_resolve_path(
        base_extracted_dir / f"student_{sid}", base_extracted_dir
    )
    student_dir.mkdir(parents=True, exist_ok=True)
    return student_dir


def save_uploaded_file(
    data: bytes,
    original_filename: str,
    base_upload_dir: Path,
    student_id: int,
) -> Tuple[Path, str]:
    """Save uploaded bytes into the student's isolated upload directory.

    Returns:
        Tuple of (resolved_file_path, stored_filename).
    """
    student_dir = get_student_upload_dir(base_upload_dir, student_id)
    safe_name = sanitize_filename(original_filename)
    unique_prefix = uuid.uuid4().hex[:10]
    stored_filename = f"{unique_prefix}_{safe_name}"
    target_path = safe_resolve_path(student_dir / stored_filename, student_dir)
    target_path.write_bytes(data)
    return target_path, stored_filename


def save_extracted_payload(
    payload: Dict[str, Any],
    document_id: int,
    base_extracted_dir: Path,
    student_id: int,
) -> Path:
    """Persist structured extracted text JSON for future RAG chunking and indexing."""
    student_dir = get_student_extracted_dir(base_extracted_dir, student_id)
    target_path = safe_resolve_path(
        student_dir / f"doc_{int(document_id)}.json", student_dir
    )
    target_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return target_path


def read_safe_file_bytes(file_path: Path, allowed_root: Path) -> bytes:
    """Read raw bytes from a file only if it resolves within allowed_root."""
    resolved = safe_resolve_path(file_path, allowed_root)
    if not resolved.exists() or not resolved.is_file():
        raise FileNotFoundError("The requested document file could not be found.")
    return resolved.read_bytes()


def safe_delete_file(file_path: Optional[Path], allowed_root: Path) -> bool:
    """Delete a file safely if it exists and resolves within allowed_root."""
    if not file_path:
        return False
    resolved = safe_resolve_path(file_path, allowed_root)
    if resolved.exists() and resolved.is_file():
        resolved.unlink()
        return True
    return False


def safe_delete_student_directories(
    student_id: int,
    base_upload_dir: Path,
    base_extracted_dir: Path,
) -> None:
    """Delete a student's isolated upload and extracted directories safely."""
    sid = _validate_student_id(student_id)
    for root in (base_upload_dir, base_extracted_dir):
        if not root.exists():
            continue
        candidate = safe_resolve_path(root / f"student_{sid}", root)
        if candidate.exists() and candidate.is_dir():
            shutil.rmtree(candidate, ignore_errors=False)
