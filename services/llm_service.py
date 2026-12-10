"""Reusable Groq LLM service with LangChain, Pydantic validation, retries, caching, and usage tracking."""

from __future__ import annotations

import hashlib
import json
import random
import re
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Type, TypeVar

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from pydantic import BaseModel, ValidationError as PydanticValidationError

from config import (
    GROQ_MAX_RETRIES,
    GROQ_TEMPERATURE,
    GROQ_TIMEOUT_SECONDS,
    get_groq_api_key,
    get_groq_model,
)
from database.db_manager import DatabaseManager
from services.student_service import ServiceError

T = TypeVar("T", bound=BaseModel)


class LLMServiceError(ServiceError):
    """Base user-safe error for LLM operations (never contains API keys)."""


class LLMConfigurationError(LLMServiceError):
    """Raised when GROQ_API_KEY is missing or unconfigured."""


class LLMAuthenticationError(LLMServiceError):
    """Raised when Groq rejects the configured API key."""


class LLMModelNotFoundError(LLMServiceError):
    """Raised when the configured Groq model does not exist or is unavailable."""


class LLMRateLimitError(LLMServiceError):
    """Raised when Groq API rate limits or quotas are exceeded."""


class LLMInvalidResponseError(LLMServiceError):
    """Raised when the LLM returns malformed JSON or fails Pydantic schema validation."""


@dataclass
class LLMCallResult:
    """Wrapper returning validated Pydantic data alongside token usage and cache status."""

    data: Any
    raw_json: str
    model: str
    cached: bool = False
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


def _extract_json_payload(raw_text: str) -> str:
    """Extract a JSON object string cleanly even if wrapped in markdown fences."""
    text = (raw_text or "").strip()
    if not text:
        raise LLMInvalidResponseError("The AI model returned an empty response.")

    # Strip ```json ... ``` fences if present
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, flags=re.IGNORECASE)
    if fence_match:
        text = fence_match.group(1).strip()

    # Locate outer JSON object boundaries if extra prose surrounds JSON
    first_brace = text.find("{")
    last_brace = text.rfind("}")
    if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
        text = text[first_brace : last_brace + 1]

    return text


def _sanitize_error_text(text: str, api_key: str) -> str:
    """Ensure API key material can never leak into logs or error messages."""
    cleaned = str(text or "")
    if api_key:
        cleaned = cleaned.replace(api_key, "[REDACTED]")
    cleaned = re.sub(r"gsk_[A-Za-z0-9_-]+", "[REDACTED_KEY]", cleaned)
    return cleaned


def _extract_token_usage(response: Any) -> Dict[str, int]:
    """Extract token counts from LangChain AIMessage metadata when available."""
    prompt_tokens = 0
    completion_tokens = 0
    total_tokens = 0

    usage_meta = getattr(response, "usage_metadata", None)
    if isinstance(usage_meta, dict):
        prompt_tokens = int(usage_meta.get("input_tokens") or 0)
        completion_tokens = int(usage_meta.get("output_tokens") or 0)
        total_tokens = int(
            usage_meta.get("total_tokens") or (prompt_tokens + completion_tokens)
        )
        return {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
        }

    resp_meta = getattr(response, "response_metadata", None)
    if isinstance(resp_meta, dict):
        token_usage = resp_meta.get("token_usage") or resp_meta.get("usage") or {}
        if isinstance(token_usage, dict):
            prompt_tokens = int(token_usage.get("prompt_tokens") or 0)
            completion_tokens = int(token_usage.get("completion_tokens") or 0)
            total_tokens = int(
                token_usage.get("total_tokens") or (prompt_tokens + completion_tokens)
            )
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
    }


def _classify_exception(exc: Exception) -> str:
    """Classify provider exceptions into auth, rate_limit, timeout, or transient."""
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    status_code = getattr(exc, "status_code", None)

    if status_code in (401, 403) or "authentication" in name or "invalid api key" in msg or "unauthorized" in msg:
        return "auth"
    if status_code == 404 or "model_not_found" in msg or "does not exist" in msg:
        return "model_not_found"
    if status_code == 429 or "ratelimit" in name or "rate limit" in msg or "quota" in msg or "429" in msg:
        return "rate_limit"
    if "timeout" in name or "timed out" in msg or "timeout" in msg:
        return "timeout"
    if status_code in (500, 502, 503, 504) or "connection" in name or "service unavailable" in msg:
        return "transient"
    return "unknown"


class GroqLLMService:
    """Reusable Groq LLM client with structured JSON validation, caching, backoff, and usage logs."""

    def __init__(
        self,
        db_manager: Optional[DatabaseManager] = None,
        model: Optional[str] = None,
        temperature: float = GROQ_TEMPERATURE,
        timeout_seconds: int = GROQ_TIMEOUT_SECONDS,
        max_retries: int = GROQ_MAX_RETRIES,
        api_key_provider: Optional[Callable[[], str]] = None,
        chat_client: Optional[Any] = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.db = db_manager
        self._explicit_model = (model or "").strip() or None
        self.temperature = float(temperature)
        self.timeout_seconds = int(timeout_seconds)
        self.max_retries = max(0, int(max_retries))
        self._api_key_provider = api_key_provider or get_groq_api_key
        self._injected_client = chat_client
        self._sleep = sleep_fn

    @property
    def model(self) -> str:
        """Return explicit model override or latest GROQ_MODEL from .env."""
        return self._explicit_model or get_groq_model()

    def is_configured(self) -> bool:
        """Return True if an injected mock client or valid GROQ_API_KEY is available."""
        if self._injected_client is not None:
            return True
        return bool(self._api_key_provider())

    def _build_client(self, temperature: float) -> Any:
        if self._injected_client is not None:
            return self._injected_client

        api_key = self._api_key_provider()
        if not api_key:
            raise LLMConfigurationError(
                "Groq API key is not configured. Add GROQ_API_KEY to your local .env file "
                "and restart the app to run AI Curriculum Analysis."
            )

        return ChatGroq(
            api_key=api_key,
            model=self.model,
            temperature=temperature,
            timeout=self.timeout_seconds,
            max_retries=0,
            model_kwargs={"response_format": {"type": "json_object"}},
        )

    @staticmethod
    def _compute_cache_key(
        model: str,
        temperature: float,
        system_prompt: str,
        user_prompt: str,
        schema_name: str,
    ) -> str:
        payload = json.dumps(
            {
                "model": model,
                "temperature": round(temperature, 3),
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "schema_name": schema_name,
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def generate_structured_json(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: Type[T],
        operation: str = "curriculum_analysis",
        temperature: Optional[float] = None,
        use_cache: bool = True,
    ) -> LLMCallResult:
        """Invoke Groq for structured JSON, validate with Pydantic, and cache successful results."""
        eff_temp = self.temperature if temperature is None else float(temperature)
        cache_key = self._compute_cache_key(
            model=self.model,
            temperature=eff_temp,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            schema_name=response_model.__name__,
        )

        # 1. Check persistent SQLite response cache first
        if use_cache and self.db is not None:
            cached = self.db.get_cached_llm_response(cache_key)
            if cached is not None:
                try:
                    parsed_dict = json.loads(cached["response_json"])
                    validated = response_model.model_validate(parsed_dict)
                    self.db.log_llm_usage(
                        model=cached["model"],
                        operation=operation,
                        prompt_tokens=0,
                        completion_tokens=0,
                        total_tokens=0,
                        cached=True,
                    )
                    return LLMCallResult(
                        data=validated,
                        raw_json=cached["response_json"],
                        model=cached["model"],
                        cached=True,
                    )
                except Exception:
                    # Corrupted cache entry: ignore and regenerate
                    pass

        # 2. Invoke Groq with bounded exponential backoff on retryable errors
        api_key = "" if self._injected_client is not None else self._api_key_provider()
        client = self._build_client(temperature=eff_temp)
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]

        last_error: Optional[Exception] = None
        response: Any = None

        for attempt in range(self.max_retries + 1):
            try:
                response = client.invoke(messages)
                break
            except Exception as exc:
                kind = _classify_exception(exc)
                last_error = exc

                if kind == "auth":
                    raise LLMAuthenticationError(
                        "Groq authentication failed. Please verify your GROQ_API_KEY in .env."
                    ) from None

                if kind == "model_not_found":
                    raise LLMModelNotFoundError(
                        f"Groq model '{self.model}' is not available on your account. "
                        "Update GROQ_MODEL in .env (for example: openai/gpt-oss-120b or openai/gpt-oss-20b) and retry."
                    ) from None

                is_retryable = kind in ("rate_limit", "timeout", "transient")
                if is_retryable and attempt < self.max_retries:
                    backoff = min(16.0, (2.0 ** attempt) + random.uniform(0.1, 0.5))
                    self._sleep(backoff)
                    continue

                if kind == "rate_limit":
                    raise LLMRateLimitError(
                        "Groq API rate limit or quota reached. Please wait a moment and click Retry."
                    ) from None
                if kind == "timeout":
                    raise LLMServiceError(
                        f"The AI request timed out after {self.timeout_seconds} seconds. "
                        "Please click Retry to resume from saved progress."
                    ) from None

                safe_msg = _sanitize_error_text(str(exc), api_key)
                raise LLMServiceError(
                    f"AI service temporarily unavailable ({safe_msg[:180]}). Please try again."
                ) from None

        if response is None:
            raise LLMServiceError(
                f"AI request failed after retries ({_sanitize_error_text(str(last_error), api_key)[:150]})."
            )

        raw_content = (
            response.content if hasattr(response, "content") else str(response)
        )
        usage = _extract_token_usage(response)

        # 3. Parse JSON and validate strictly via Pydantic
        try:
            json_str = _extract_json_payload(str(raw_content))
            parsed_obj = json.loads(json_str)
        except (json.JSONDecodeError, LLMInvalidResponseError) as exc:
            raise LLMInvalidResponseError(
                "The AI returned an improperly formatted response instead of valid JSON. "
                "Please click Retry."
            ) from exc

        try:
            validated_model = response_model.model_validate(parsed_obj)
        except PydanticValidationError as exc:
            raise LLMInvalidResponseError(
                "The AI curriculum output did not match the required structure. Please click Retry."
            ) from exc

        canonical_json = validated_model.model_dump_json()

        # 4. Persist successful validated response to cache and usage log
        if self.db is not None:
            if use_cache:
                self.db.save_cached_llm_response(
                    cache_key=cache_key,
                    model=self.model,
                    response_json=canonical_json,
                    prompt_tokens=usage["prompt_tokens"],
                    completion_tokens=usage["completion_tokens"],
                    total_tokens=usage["total_tokens"],
                )
            self.db.log_llm_usage(
                model=self.model,
                operation=operation,
                prompt_tokens=usage["prompt_tokens"],
                completion_tokens=usage["completion_tokens"],
                total_tokens=usage["total_tokens"],
                cached=False,
            )

        return LLMCallResult(
            data=validated_model,
            raw_json=canonical_json,
            model=self.model,
            cached=False,
            prompt_tokens=usage["prompt_tokens"],
            completion_tokens=usage["completion_tokens"],
            total_tokens=usage["total_tokens"],
        )

    def get_usage_summary(self) -> Dict[str, Any]:
        """Return cumulative LLM usage and cache hit statistics."""
        if self.db is None:
            return {
                "total_calls": 0,
                "cache_hits": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
            }
        return self.db.get_llm_usage_summary()
