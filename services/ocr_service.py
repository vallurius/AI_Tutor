"""Local OCR service powered by RapidOCR (ONNX Runtime) — 100% local with no external APIs."""

from __future__ import annotations

import io
import threading
from typing import Any, Callable, List, Optional

from PIL import Image


class OCRService:
    """Extracts text locally from images using RapidOCR with lazy singleton initialization."""

    _engine: Optional[Any] = None
    _init_attempted: bool = False
    _init_error: str = ""
    _lock = threading.Lock()

    def __init__(
        self,
        ocr_fn: Optional[Callable[[bytes], str]] = None,
    ) -> None:
        self._custom_ocr_fn = ocr_fn

    def is_available(self) -> bool:
        """Return True when an injected OCR function or RapidOCR engine is ready."""
        if self._custom_ocr_fn is not None:
            return True
        return self._get_engine() is not None

    def get_status(self) -> dict:
        """Return diagnostic availability status for Developer Tools."""
        if self._custom_ocr_fn is not None:
            return {"available": True, "engine": "custom", "error": ""}
        available = self._get_engine() is not None
        return {
            "available": available,
            "engine": "rapidocr-onnxruntime",
            "error": "" if available else self._init_error,
        }

    @classmethod
    def _get_engine(cls) -> Optional[Any]:
        """Load the RapidOCR engine once per process and reuse across calls."""
        if cls._init_attempted:
            return cls._engine
        with cls._lock:
            if cls._init_attempted:
                return cls._engine
            cls._init_attempted = True
            try:
                from rapidocr_onnxruntime import RapidOCR

                cls._engine = RapidOCR()
                cls._init_error = ""
            except Exception as exc:
                cls._engine = None
                cls._init_error = f"{type(exc).__name__}: {exc}"
            return cls._engine

    @staticmethod
    def _normalize_image_bytes(image_bytes: bytes) -> bytes:
        """Ensure image bytes are in clean RGB PNG format for reliable OCR."""
        with Image.open(io.BytesIO(image_bytes)) as img:
            if img.mode not in ("RGB", "L"):
                img = img.convert("RGB")
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            return buf.getvalue()

    def extract_text_from_image_bytes(self, image_bytes: bytes) -> str:
        """Run local OCR on raw image bytes and return recognized lines joined cleanly."""
        if not image_bytes:
            return ""

        if self._custom_ocr_fn is not None:
            return (self._custom_ocr_fn(image_bytes) or "").strip()

        engine = self._get_engine()
        if engine is None:
            return ""

        try:
            normalized = self._normalize_image_bytes(image_bytes)
            result, _ = engine(normalized)
        except Exception:
            return ""

        if not result:
            return ""

        lines: List[str] = []
        for item in result:
            # RapidOCR returns [box, text, confidence] tuples/lists
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                text = str(item[1] or "").strip()
                if text:
                    lines.append(text)
        return "\n".join(lines).strip()
