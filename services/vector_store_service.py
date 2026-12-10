"""Persistent ChromaDB vector store with strict student-level isolation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import chromadb
from chromadb.config import Settings

from config import (
    CHROMA_COLLECTION_NAME,
    EMBEDDING_MODEL,
    INDEXING_VERSION,
    VECTOR_DB_PATH,
)
from models.curriculum_models import DocumentChunk, RetrievedChunk
from services.student_service import ServiceError


class VectorStoreError(ServiceError):
    """Raised when persistent vector database operations fail."""


class VectorStoreService:
    """Manages persistent ChromaDB storage, upsert deduplication, deletion, and isolated queries."""

    def __init__(
        self,
        persist_directory: Path = VECTOR_DB_PATH,
        collection_name: str = CHROMA_COLLECTION_NAME,
        embedding_model: str = EMBEDDING_MODEL,
        indexing_version: str = INDEXING_VERSION,
    ) -> None:
        self.persist_directory = Path(persist_directory).resolve()
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self.embedding_model = embedding_model
        self.indexing_version = indexing_version

        try:
            self._client = chromadb.PersistentClient(
                path=str(self.persist_directory),
                settings=Settings(anonymized_telemetry=False),
            )
            self._collection = self._client.get_or_create_collection(
                name=self.collection_name,
                metadata={
                    "hnsw:space": "cosine",
                    "embedding_model": self.embedding_model,
                    "indexing_version": self.indexing_version,
                },
            )
        except Exception as exc:
            raise VectorStoreError(
                "Could not initialize persistent local vector database (ChromaDB)."
            ) from exc

    def upsert_chunks(
        self,
        chunks: Sequence[DocumentChunk],
        embeddings: Sequence[Sequence[float]],
    ) -> int:
        """Upsert chunk embeddings using deterministic IDs to prevent duplicate vectors."""
        if len(chunks) != len(embeddings):
            raise VectorStoreError("Chunk count and embedding count do not match.")
        if not chunks:
            return 0

        ids: List[str] = []
        documents: List[str] = []
        metadatas: List[Dict[str, Any]] = []
        vectors: List[List[float]] = []

        for chunk, vec in zip(chunks, embeddings):
            meta = chunk.to_chroma_metadata()
            meta["embedding_model"] = self.embedding_model
            meta["indexing_version"] = self.indexing_version
            ids.append(chunk.chunk_id)
            documents.append(chunk.text)
            metadatas.append(meta)
            vectors.append([float(v) for v in vec])

        try:
            self._collection.upsert(
                ids=ids,
                documents=documents,
                metadatas=metadatas,
                embeddings=vectors,
            )
        except Exception as exc:
            raise VectorStoreError(
                "Failed to store document embeddings in local vector database."
            ) from exc

        return len(ids)

    def delete_document_vectors(self, student_id: int, document_id: int) -> int:
        """Remove all vector entries associated with a specific student document."""
        where_filter: Dict[str, Any] = {
            "$and": [
                {"student_id": int(student_id)},
                {"document_id": int(document_id)},
            ]
        }
        try:
            existing = self._collection.get(where=where_filter, include=[])
            ids = existing.get("ids") or []
            if ids:
                self._collection.delete(ids=ids)
            return len(ids)
        except Exception as exc:
            raise VectorStoreError(
                "Failed to remove document vectors from local vector database."
            ) from exc

    def delete_subject_vectors(self, student_id: int, subject: str) -> int:
        """Remove all vectors belonging to a student's specific subject."""
        where_filter: Dict[str, Any] = {
            "$and": [
                {"student_id": int(student_id)},
                {"subject": str(subject)},
            ]
        }
        try:
            existing = self._collection.get(where=where_filter, include=[])
            ids = existing.get("ids") or []
            if ids:
                self._collection.delete(ids=ids)
            return len(ids)
        except Exception as exc:
            raise VectorStoreError(
                "Failed to clear subject vectors from local vector database."
            ) from exc

    def delete_student_vectors(self, student_id: int) -> int:
        """Remove ALL vector entries owned by a student (used on confirmed profile deletion)."""
        where_filter: Dict[str, Any] = {"student_id": int(student_id)}
        try:
            existing = self._collection.get(where=where_filter, include=[])
            ids = existing.get("ids") or []
            if ids:
                self._collection.delete(ids=ids)
            return len(ids)
        except Exception as exc:
            raise VectorStoreError(
                "Failed to clean up student vectors from local vector database."
            ) from exc

    def count_document_vectors(self, student_id: int, document_id: int) -> int:
        """Count indexed chunks for a single document."""
        existing = self._collection.get(
            where={
                "$and": [
                    {"student_id": int(student_id)},
                    {"document_id": int(document_id)},
                ]
            },
            include=[],
        )
        return len(existing.get("ids") or [])

    def query_similar(
        self,
        query_embedding: Sequence[float],
        student_id: int,
        subject: Optional[str] = None,
        unit_chapter: Optional[str] = None,
        material_types: Optional[Sequence[str]] = None,
        exclude_answer_keys: bool = False,
        top_k: int = 5,
    ) -> List[RetrievedChunk]:
        """Run semantic search strictly scoped to student_id with optional metadata filters."""
        sid = int(student_id)
        conditions: List[Dict[str, Any]] = [{"student_id": sid}]

        if subject and subject != "All":
            conditions.append({"subject": str(subject)})

        if unit_chapter and unit_chapter != "All":
            conditions.append({"unit_chapter": str(unit_chapter)})

        if material_types:
            cleaned_types = [str(mt) for mt in material_types if str(mt).strip()]
            if len(cleaned_types) == 1:
                conditions.append({"material_type": cleaned_types[0]})
            elif len(cleaned_types) > 1:
                conditions.append({"material_type": {"$in": cleaned_types}})

        if exclude_answer_keys:
            conditions.append({"is_answer_key": False})

        where_filter: Dict[str, Any] = (
            conditions[0] if len(conditions) == 1 else {"$and": conditions}
        )

        # Avoid requesting more results than matching entries exist in ChromaDB
        matching = self._collection.get(where=where_filter, include=[])
        available_count = len(matching.get("ids") or [])
        if available_count == 0:
            return []

        n_results = max(1, min(int(top_k), available_count))

        try:
            raw = self._collection.query(
                query_embeddings=[[float(v) for v in query_embedding]],
                n_results=n_results,
                where=where_filter,
                include=["documents", "metadatas", "distances"],
            )
        except Exception as exc:
            raise VectorStoreError(
                "Semantic search query failed against the local vector database."
            ) from exc

        ids_list = (raw.get("ids") or [[]])[0]
        docs_list = (raw.get("documents") or [[]])[0]
        metas_list = (raw.get("metadatas") or [[]])[0]
        dists_list = (raw.get("distances") or [[]])[0]

        results: List[RetrievedChunk] = []
        for chunk_id, text, meta, dist in zip(ids_list, docs_list, metas_list, dists_list):
            if not isinstance(meta, dict):
                continue
            # Defense-in-depth verification: never emit another student's chunk
            if int(meta.get("student_id", -1)) != sid:
                continue

            raw_page = meta.get("page_number")
            page_num = int(raw_page) if isinstance(raw_page, int) and raw_page > 0 else None
            distance_val = float(dist)
            # Cosine distance in [0, 2] -> intuitive relevance score in [0, 1]
            relevance = max(0.0, min(1.0, 1.0 - distance_val))

            doc_name = str(meta.get("document_name") or "")
            unit_str = str(meta.get("unit_chapter") or "")
            citation_parts = [doc_name]
            if unit_str:
                citation_parts.append(unit_str)
            if page_num is not None:
                citation_parts.append(f"Page {page_num}")
            citation = " • ".join(p for p in citation_parts if p)

            results.append(
                RetrievedChunk(
                    chunk_id=str(chunk_id),
                    text=str(text or ""),
                    relevance_score=round(relevance, 4),
                    distance=round(distance_val, 4),
                    student_id=sid,
                    subject=str(meta.get("subject") or ""),
                    unit_chapter=unit_str,
                    document_id=int(meta.get("document_id") or 0),
                    document_name=doc_name,
                    material_type=str(meta.get("material_type") or ""),
                    page_number=page_num,
                    is_answer_key=bool(meta.get("is_answer_key", False)),
                    citation=citation,
                )
            )

        return results

    def get_collection_stats(
        self, student_id: Optional[int] = None, subject: Optional[str] = None
    ) -> Dict[str, Any]:
        """Return vector count and indexing configuration metadata."""
        if student_id is None:
            vector_count = self._collection.count()
        else:
            conditions: List[Dict[str, Any]] = [{"student_id": int(student_id)}]
            if subject and subject != "All":
                conditions.append({"subject": str(subject)})
            where_filter: Dict[str, Any] = (
                conditions[0] if len(conditions) == 1 else {"$and": conditions}
            )
            matched = self._collection.get(where=where_filter, include=[])
            vector_count = len(matched.get("ids") or [])

        return {
            "collection_name": self.collection_name,
            "vector_count": int(vector_count),
            "embedding_model": self.embedding_model,
            "indexing_version": self.indexing_version,
            "persist_directory": str(self.persist_directory),
        }
