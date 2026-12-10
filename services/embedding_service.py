"""Local sentence-transformers embedding service (all-MiniLM-L6-v2) with model reuse and batching."""

from __future__ import annotations

import threading
from typing import Any, Callable, Dict, List, Optional, Sequence

from config import EMBEDDING_BATCH_SIZE, EMBEDDING_MODEL
from services.student_service import ServiceError


class EmbeddingServiceError(ServiceError):
    """Raised when local embedding model initialization or encoding fails."""


class EmbeddingService:
    """Generates dense vector embeddings locally using sentence-transformers without external APIs."""

    _model_cache: Dict[str, Any] = {}
    _lock = threading.Lock()

    def __init__(
        self,
        model_name: str = EMBEDDING_MODEL,
        batch_size: int = EMBEDDING_BATCH_SIZE,
        embed_fn: Optional[Callable[[List[str]], List[List[float]]]] = None,
    ) -> None:
        self.model_name = (model_name or EMBEDDING_MODEL).strip()
        self.batch_size = max(1, int(batch_size))
        self._custom_embed_fn = embed_fn

    def _get_model(self) -> Any:
        """Load the SentenceTransformer model once per process and reuse across calls."""
        if self.model_name in self._model_cache:
            return self._model_cache[self.model_name]

        with self._lock:
            if self.model_name in self._model_cache:
                return self._model_cache[self.model_name]
            try:
                from sentence_transformers import SentenceTransformer

                model = SentenceTransformer(self.model_name)
                self._model_cache[self.model_name] = model
                return model
            except Exception as exc:
                raise EmbeddingServiceError(
                    f"Could not load local embedding model '{self.model_name}'. "
                    "Ensure sentence-transformers is installed and the model can be downloaded once for local caching."
                ) from exc

    def embed_texts(
        self,
        texts: Sequence[str],
        on_progress: Optional[Callable[[int, int], None]] = None,
    ) -> List[List[float]]:
        """Embed a sequence of texts locally in configurable batches."""
        text_list = [str(t or "") for t in texts]
        total = len(text_list)
        if total == 0:
            return []

        all_vectors: List[List[float]] = []

        try:
            for start in range(0, total, self.batch_size):
                batch = text_list[start : start + self.batch_size]
                if self._custom_embed_fn is not None:
                    batch_vecs = self._custom_embed_fn(batch)
                else:
                    model = self._get_model()
                    encoded = model.encode(
                        batch,
                        batch_size=len(batch),
                        show_progress_bar=False,
                        normalize_embeddings=True,
                    )
                    batch_vecs = [
                        [float(val) for val in row] for row in encoded.tolist()
                    ]

                all_vectors.extend(batch_vecs)
                if on_progress is not None:
                    on_progress(min(start + len(batch), total), total)
        except EmbeddingServiceError:
            raise
        except Exception as exc:
            raise EmbeddingServiceError(
                "Embedding generation failed while processing study materials locally."
            ) from exc

        return all_vectors

    def embed_query(self, query: str) -> List[float]:
        """Embed a single semantic search query string."""
        cleaned = (query or "").strip()
        if not cleaned:
            raise EmbeddingServiceError("Search query cannot be empty.")
        vectors = self.embed_texts([cleaned])
        return vectors[0]
