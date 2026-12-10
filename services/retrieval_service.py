"""Reusable RAG semantic retrieval service with strict student isolation and grounded citations."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from models.curriculum_models import RetrievedChunk
from services.embedding_service import EmbeddingService
from services.vector_store_service import VectorStoreService


class RetrievalService:
    """Retrieves semantically relevant chunks strictly within a student's own study materials."""

    def __init__(
        self,
        embedding_service: EmbeddingService,
        vector_store: VectorStoreService,
    ) -> None:
        self.embedder = embedding_service
        self.vector_store = vector_store

    def retrieve(
        self,
        student_id: int,
        query: str,
        subject: Optional[str] = None,
        unit_chapter: Optional[str] = None,
        top_k: int = 5,
        material_types: Optional[Sequence[str]] = None,
        exclude_answer_keys: bool = False,
        min_relevance: float = 0.0,
    ) -> Dict[str, Any]:
        """Execute a student-isolated semantic search and return chunks with grounded citations."""
        cleaned_query = (query or "").strip()
        if not cleaned_query:
            return {
                "query": "",
                "student_id": int(student_id),
                "subject": subject or "All",
                "unit_chapter": unit_chapter or "All",
                "has_results": False,
                "message": "Please enter a search query.",
                "results": [],
                "citations": [],
            }

        query_embedding = self.embedder.embed_query(cleaned_query)
        raw_hits: List[RetrievedChunk] = self.vector_store.query_similar(
            query_embedding=query_embedding,
            student_id=int(student_id),
            subject=subject,
            unit_chapter=unit_chapter,
            material_types=material_types,
            exclude_answer_keys=exclude_answer_keys,
            top_k=max(1, int(top_k)),
        )

        filtered_hits = [
            hit for hit in raw_hits if hit.relevance_score >= float(min_relevance)
        ]

        if not filtered_hits:
            return {
                "query": cleaned_query,
                "student_id": int(student_id),
                "subject": subject or "All",
                "unit_chapter": unit_chapter or "All",
                "has_results": False,
                "message": (
                    "No relevant indexed study materials matched your query. "
                    "Make sure study materials for this subject have been indexed."
                ),
                "results": [],
                "citations": [],
            }

        citations: List[Dict[str, Any]] = []
        seen_citations = set()
        for hit in filtered_hits:
            cite_key = (hit.document_id, hit.document_name, hit.unit_chapter, hit.page_number)
            if cite_key not in seen_citations:
                seen_citations.add(cite_key)
                citations.append(
                    {
                        "document_id": hit.document_id,
                        "document_name": hit.document_name,
                        "unit_chapter": hit.unit_chapter,
                        "page_number": hit.page_number,
                        "material_type": hit.material_type,
                        "is_answer_key": hit.is_answer_key,
                        "formatted": hit.citation,
                    }
                )

        return {
            "query": cleaned_query,
            "student_id": int(student_id),
            "subject": subject or "All",
            "unit_chapter": unit_chapter or "All",
            "has_results": True,
            "message": f"Retrieved {len(filtered_hits)} relevant chunk(s).",
            "results": filtered_hits,
            "citations": citations,
        }
