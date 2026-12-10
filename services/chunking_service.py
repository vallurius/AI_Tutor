"""Reusable LangChain-powered document chunking service preserving headings, pages, and metadata."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import CHUNK_OVERLAP, CHUNK_SIZE
from models.curriculum_models import DocumentChunk

_HEADING_RE = re.compile(
    r"^(#{1,4}\s+.+|(?:unit|chapter|section|lesson|topic|module)\s+[\dA-Za-zIVX]+[:.\-\s].*|[A-Z][A-Z0-9\s,&:-]{4,60})$",
    flags=re.IGNORECASE,
)


def _detect_heading_line(text: str) -> str:
    """Detect a leading heading or section title from a chunk or page block."""
    for line in (text or "").splitlines()[:4]:
        stripped = line.strip()
        if not stripped or stripped.startswith("--- Page "):
            continue
        if len(stripped) <= 90 and _HEADING_RE.match(stripped):
            return stripped
        break
    return ""


class ChunkingService:
    """Splits extracted Phase 1 documents into deterministic, metadata-rich RAG chunks."""

    def __init__(
        self,
        chunk_size: int = CHUNK_SIZE,
        chunk_overlap: int = CHUNK_OVERLAP,
    ) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be a positive integer.")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size.")

        self.chunk_size = int(chunk_size)
        self.chunk_overlap = int(chunk_overlap)
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            separators=[
                "\n\n## ",
                "\n\n# ",
                "\n\n",
                "\n",
                ". ",
                " ",
                "",
            ],
            keep_separator=True,
        )

    @staticmethod
    def make_chunk_id(
        student_id: int,
        document_id: int,
        content_hash: str,
        page_number: Optional[int],
        chunk_index: int,
    ) -> str:
        """Generate a deterministic unique chunk ID tied to student, document, hash, and position."""
        page_tag = f"p{page_number}" if page_number is not None else "p0"
        hash_short = (content_hash or "nohash")[:10]
        return f"chk_s{int(student_id)}_d{int(document_id)}_{hash_short}_{page_tag}_{chunk_index:04d}"

    def chunk_document(self, doc: Dict[str, Any]) -> List[DocumentChunk]:
        """Chunk a single extracted document without mixing unrelated documents."""
        if doc.get("requires_ocr"):
            return []

        student_id = int(doc["student_id"])
        document_id = int(doc["id"])
        subject = str(doc["subject"])
        unit_chapter = str(doc.get("unit_chapter") or "")
        document_name = str(doc["original_filename"])
        material_type = str(doc["material_type"])
        content_hash = str(doc["content_hash"])
        is_answer_key = (
            bool(doc.get("is_answer_key"))
            or material_type.strip().lower() == "answer key"
        )

        pages: List[Dict[str, Any]] = list(doc.get("extracted_pages") or [])
        segments: List[Dict[str, Any]] = []

        if pages:
            for page_obj in pages:
                page_text = str(page_obj.get("text") or "").strip()
                if not page_text:
                    continue
                page_num = page_obj.get("page")
                segments.append(
                    {
                        "page_number": int(page_num) if page_num is not None else None,
                        "text": page_text,
                    }
                )
        else:
            raw_text = str(doc.get("extracted_text") or "").strip()
            if raw_text:
                segments.append({"page_number": None, "text": raw_text})

        if not segments:
            return []

        chunks: List[DocumentChunk] = []
        active_heading = ""
        global_idx = 0

        for seg in segments:
            page_num: Optional[int] = seg["page_number"]
            seg_text: str = seg["text"]

            # Track heading context across split pieces within the same document
            page_heading = _detect_heading_line(seg_text)
            if page_heading:
                active_heading = page_heading

            split_pieces = self._splitter.split_text(seg_text)
            for piece in split_pieces:
                cleaned_piece = piece.strip()
                if not cleaned_piece:
                    continue

                piece_heading = _detect_heading_line(cleaned_piece)
                if piece_heading:
                    active_heading = piece_heading
                    final_text = cleaned_piece
                elif active_heading and active_heading not in cleaned_piece:
                    # Preserve active section heading on continuation chunks when it fits cleanly
                    candidate = f"{active_heading}\n{cleaned_piece}"
                    final_text = (
                        candidate
                        if len(candidate) <= self.chunk_size + 120
                        else cleaned_piece
                    )
                else:
                    final_text = cleaned_piece

                chunk_id = self.make_chunk_id(
                    student_id=student_id,
                    document_id=document_id,
                    content_hash=content_hash,
                    page_number=page_num,
                    chunk_index=global_idx,
                )
                chunks.append(
                    DocumentChunk(
                        chunk_id=chunk_id,
                        text=final_text,
                        student_id=student_id,
                        subject=subject,
                        unit_chapter=unit_chapter,
                        document_id=document_id,
                        document_name=document_name,
                        material_type=material_type,
                        page_number=page_num,
                        content_hash=content_hash,
                        is_answer_key=is_answer_key,
                        chunk_index=global_idx,
                    )
                )
                global_idx += 1

        return chunks
