"""Provider-agnostic LLM service supporting Groq and OpenAI with caching, fallback, and daily spend caps."""

from __future__ import annotations

import hashlib
import json
import random
import re
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Type, TypeVar

from pydantic import BaseModel, ValidationError as PydanticValidationError

from config import (
    GROQ_MAX_RETRIES,
    GROQ_TEMPERATURE,
    GROQ_TIMEOUT_SECONDS,
    estimate_llm_cost_usd,
    get_llm_daily_spend_limit_usd,
    get_llm_max_output_tokens,
    get_llm_provider,
    is_openai_fallback_enabled,
)
from database.db_manager import DatabaseManager
from services.llm_providers import (
    BaseLLMProvider,
    GroqProvider,
    OpenAIProvider,
    RawLLMOutput,
)
from services.student_service import ServiceError

T = TypeVar("T", bound=BaseModel)


class LLMServiceError(ServiceError):
    """Base user-safe error for LLM operations (never exposes API keys)."""


class LLMConfigurationError(LLMServiceError):
    """Raised when the selected LLM provider has no valid API key configured."""


class LLMAuthenticationError(LLMServiceError):
    """Raised when the provider rejects the configured API key."""


class LLMModelNotFoundError(LLMServiceError):
    """Raised when the configured model does not exist or is unavailable."""


class LLMRateLimitError(LLMServiceError):
    """Raised when provider API rate limits or quotas are exceeded."""


class LLMSpendLimitExceededError(LLMServiceError):
    """Raised when today's estimated API spend reaches the configured daily limit."""


class LLMInvalidResponseError(LLMServiceError):
    """Raised when the LLM returns malformed JSON or fails Pydantic schema validation."""


@dataclass
class LLMCallResult:
    """Validated Pydantic response with provider, token usage, cost, fallback, and cache info."""

    data: Any
    raw_json: str
    model: str
    provider: str = "groq"
    cached: bool = False
    fallback_used: bool = False
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0


def _extract_json_payload(raw_text: str) -> str:
    """Extract a JSON object string cleanly even if wrapped in markdown fences."""
    text = (raw_text or "").strip()
    if not text:
        raise LLMInvalidResponseError("The AI model returned an empty response.")

    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, flags=re.IGNORECASE)
    if fence_match:
        text = fence_match.group(1).strip()

    first_brace = text.find("{")
    last_brace = text.rfind("}")
    if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
        text = text[first_brace : last_brace + 1]

    return text


def _repair_json_escapes(text: str) -> str:
    """Escape invalid JSON backslashes (e.g., LaTeX \\sqrt, \\leq, \\cdot) without breaking valid escapes."""
    return re.sub(r'(?<!\\)\\(?!["\\/bfnrtu])', r"\\\\", text)


def _parse_json_resilient(raw_text: str) -> Any:
    """Extract and parse JSON payload, repairing unescaped LaTeX backslashes when needed."""
    json_str = _extract_json_payload(raw_text)
    try:
        return json.loads(json_str)
    except json.JSONDecodeError:
        repaired = _repair_json_escapes(json_str)
        return json.loads(repaired)


def _sanitize_error_text(text: str, api_key: str = "") -> str:
    """Ensure Groq (gsk_*) and OpenAI (sk-*) API keys can never leak into logs or UI."""
    cleaned = str(text or "")
    if api_key:
        cleaned = cleaned.replace(api_key, "[REDACTED]")
    cleaned = re.sub(r"gsk_[A-Za-z0-9_-]+", "[REDACTED_KEY]", cleaned)
    cleaned = re.sub(r"sk-[A-Za-z0-9_-]+", "[REDACTED_KEY]", cleaned)
    return cleaned


def _extract_retry_after_seconds(exc: Exception) -> Optional[float]:
    """Extract wait hint from Groq/OpenAI 429 error text (e.g., 'Please try again in 8.4s')."""
    msg = str(exc or "")
    m = re.search(r"try again in\s+(\d+(?:\.\d+)?)\s*(ms|s|m)\b", msg, flags=re.IGNORECASE)
    if not m:
        return None
    val = float(m.group(1))
    unit = m.group(2).lower()
    if unit == "ms":
        return max(0.2, val / 1000.0)
    if unit == "m":
        return min(25.0, val * 60.0)
    return min(25.0, val + 0.5)


def _classify_exception(exc: Exception) -> str:
    """Classify provider exceptions into auth, model_not_found, rate_limit, timeout, or transient."""
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    status_code = getattr(exc, "status_code", None)

    if status_code in (401, 403) or "authentication" in name or "invalid api key" in msg or "unauthorized" in msg:
        return "auth"
    if status_code == 404 or "model_not_found" in msg or "does not exist" in msg:
        return "model_not_found"
    if "json_validate_failed" in msg or "failed to generate json" in msg:
        return "json_mode_failed"
    if "length limit was reached" in msg or "lengthfinishreasonerror" in name or "max_tokens" in msg:
        return "length_limit"
    if "insufficient_quota" in msg or "exceeded your current quota" in msg or "check your plan and billing" in msg:
        return "quota_exceeded"
    if status_code == 429 or "ratelimit" in name or "rate limit" in msg or "quota" in msg or "429" in msg:
        return "rate_limit"
    if "timeout" in name or "timed out" in msg or "timeout" in msg:
        return "timeout"
    if status_code in (500, 502, 503, 504) or "connection" in name or "service unavailable" in msg:
        return "transient"
    return "unknown"


class LLMService:
    """Reusable provider-agnostic LLM service for all curriculum, assessment, and future AI agents."""

    def __init__(
        self,
        db_manager: Optional[DatabaseManager] = None,
        provider_name: Optional[str] = None,
        providers: Optional[Dict[str, BaseLLMProvider]] = None,
        temperature: float = GROQ_TEMPERATURE,
        timeout_seconds: int = GROQ_TIMEOUT_SECONDS,
        max_retries: int = GROQ_MAX_RETRIES,
        max_output_tokens: Optional[int] = None,
        daily_spend_limit_usd: Optional[float] = None,
        enable_openai_fallback: Optional[bool] = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.db = db_manager
        self._explicit_provider = (provider_name or "").strip().lower() or None
        self._providers: Dict[str, BaseLLMProvider] = (
            dict(providers)
            if providers is not None
            else {
                "groq": GroqProvider(),
                "openai": OpenAIProvider(),
            }
        )
        self.temperature = float(temperature)
        self.timeout_seconds = int(timeout_seconds)
        self.max_retries = max(0, int(max_retries))
        self._explicit_max_output_tokens = (
            int(max_output_tokens) if max_output_tokens is not None else None
        )
        self._explicit_daily_spend_limit = (
            float(daily_spend_limit_usd) if daily_spend_limit_usd is not None else None
        )
        self._explicit_fallback = enable_openai_fallback
        self._sleep = sleep_fn

    @property
    def active_provider_name(self) -> str:
        """Return configured primary provider ('groq' default if configured, or 'openai')."""
        chosen = self._explicit_provider or get_llm_provider()
        if chosen in self._providers:
            return chosen
        return "groq" if "groq" in self._providers else next(iter(self._providers))

    @property
    def model(self) -> str:
        """Return active model name for the primary provider."""
        return self._providers[self.active_provider_name].get_model()

    @property
    def max_output_tokens(self) -> int:
        return (
            self._explicit_max_output_tokens
            if self._explicit_max_output_tokens is not None
            else get_llm_max_output_tokens()
        )

    @property
    def daily_spend_limit_usd(self) -> float:
        return (
            self._explicit_daily_spend_limit
            if self._explicit_daily_spend_limit is not None
            else get_llm_daily_spend_limit_usd()
        )

    @property
    def openai_fallback_enabled(self) -> bool:
        if self._explicit_fallback is not None:
            return bool(self._explicit_fallback)
        return is_openai_fallback_enabled()

    def get_provider(self, name: Optional[str] = None) -> BaseLLMProvider:
        key = (name or self.active_provider_name).strip().lower()
        if key not in self._providers:
            raise LLMConfigurationError(f"Unsupported LLM provider '{key}'.")
        return self._providers[key]

    def is_configured(self) -> bool:
        """Return True if the active provider (or an explicitly enabled fallback) is configured."""
        primary = self.get_provider()
        if primary.is_configured():
            return True
        if (
            primary.provider_name == "groq"
            and self.openai_fallback_enabled
            and "openai" in self._providers
            and self._providers["openai"].is_configured()
        ):
            return True
        return False

    def get_provider_status(self) -> Dict[str, Any]:
        """Return safe configuration summary for Developer Tools (never includes API keys)."""
        groq_p = self._providers.get("groq")
        openai_p = self._providers.get("openai")
        today_spend = self.db.get_daily_spend_usd() if self.db is not None else 0.0
        return {
            "active_provider": self.active_provider_name,
            "active_model": self.model,
            "groq_configured": groq_p.is_configured() if groq_p else False,
            "groq_model": groq_p.get_model() if groq_p else "",
            "openai_configured": openai_p.is_configured() if openai_p else False,
            "openai_model": openai_p.get_model() if openai_p else "",
            "openai_fallback_enabled": self.openai_fallback_enabled,
            "max_output_tokens": self.max_output_tokens,
            "daily_spend_limit_usd": self.daily_spend_limit_usd,
            "today_spend_usd": today_spend,
        }

    @staticmethod
    def _compute_cache_key(
        temperature: float,
        system_prompt: str,
        user_prompt: str,
        schema_name: str,
    ) -> str:
        """Provider-agnostic cache key so identical validated results are reused cleanly."""
        payload = json.dumps(
            {
                "temperature": round(temperature, 3),
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "schema_name": schema_name,
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _enforce_daily_spend_limit(self) -> None:
        """Block new live API calls when today's estimated spend meets or exceeds the daily cap."""
        limit = self.daily_spend_limit_usd
        if limit <= 0.0 or self.db is None:
            return
        today_spend = self.db.get_daily_spend_usd()
        if today_spend >= limit:
            raise LLMSpendLimitExceededError(
                f"Daily AI spending limit reached (${today_spend:.4f} / ${limit:.2f} USD). "
                "Cached results remain available, or adjust LLM_DAILY_SPEND_LIMIT_USD in .env."
            )

    def _invoke_provider_with_backoff(
        self,
        provider: BaseLLMProvider,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_tokens: int,
        retries_override: Optional[int] = None,
    ) -> RawLLMOutput:
        if not provider.is_configured():
            env_hint = (
                "OPENAI_API_KEY" if provider.provider_name == "openai" else "GROQ_API_KEY"
            )
            raise LLMConfigurationError(
                f"{provider.provider_name.title()} API key is not configured. "
                f"Add {env_hint} to your local .env file and retry."
            )

        api_key = provider.get_api_key_for_redaction()
        last_error: Optional[Exception] = None
        use_json_mode = True
        effective_user_prompt = user_prompt
        effective_max_tokens = int(max_tokens)
        json_fallback_tried = False
        length_fallback_tried = False
        effective_max_retries = (
            max(0, int(retries_override))
            if retries_override is not None
            else self.max_retries
        )

        attempt = 0
        while True:
            try:
                return provider.invoke_json(
                    system_prompt=system_prompt,
                    user_prompt=effective_user_prompt,
                    temperature=temperature,
                    max_output_tokens=effective_max_tokens,
                    timeout_seconds=self.timeout_seconds,
                    use_json_mode=use_json_mode,
                )
            except Exception as exc:
                kind = _classify_exception(exc)
                last_error = exc

                if kind == "auth":
                    raise LLMAuthenticationError(
                        f"{provider.provider_name.title()} authentication failed. "
                        "Please verify your API key in .env."
                    ) from None

                if kind == "model_not_found":
                    env_var = (
                        "OPENAI_MODEL" if provider.provider_name == "openai" else "GROQ_MODEL"
                    )
                    raise LLMModelNotFoundError(
                        f"{provider.provider_name.title()} model '{provider.get_model()}' is not available. "
                        f"Update {env_var} in .env and retry."
                    ) from None

                # OpenAI reasoning models (e.g. gpt-5.4-mini) can hit LengthFinishReasonError when
                # reasoning + JSON exceeds max_completion_tokens. Retry once with higher headroom & brevity hint.
                if kind == "length_limit" and not length_fallback_tried:
                    length_fallback_tried = True
                    effective_max_tokens = min(12000, max(effective_max_tokens * 2, 8192))
                    effective_user_prompt = (
                        effective_user_prompt
                        + "\n\nBREVITY REMINDER: Keep descriptions/explanations to 1-2 short sentences and limit "
                        "lists to the top 3-4 items so the complete JSON finishes well within the output token limit."
                    )
                    continue

                # Groq strict JSON mode can fail on LaTeX backslashes or long outputs (HTTP 400 json_validate_failed).
                # Retry once without strict response_format so our resilient JSON parser + Pydantic can validate it.
                if kind == "json_mode_failed" and not json_fallback_tried:
                    json_fallback_tried = True
                    use_json_mode = False
                    effective_user_prompt = (
                        user_prompt
                        + "\n\nCRITICAL JSON FORMATTING REMINDER: Return ONE complete, valid JSON object only. "
                        "Double-escape every LaTeX backslash inside JSON strings (e.g., \\\\frac, \\\\sqrt, \\\\leq, \\\\times) "
                        "and keep explanations concise so the entire JSON object closes cleanly."
                    )
                    continue

                if kind == "quota_exceeded":
                    raise LLMRateLimitError(
                        f"{provider.provider_name.title()} account quota or billing limit reached "
                        "(insufficient_quota). Check your API credit balance / project spend limit on "
                        "platform.openai.com (or switch LLM_PROVIDER in .env / Streamlit Secrets)."
                    ) from None

                is_retryable = kind in ("rate_limit", "timeout", "transient")
                if is_retryable and attempt < effective_max_retries:
                    retry_hint = (
                        _extract_retry_after_seconds(exc) if kind == "rate_limit" else None
                    )
                    if retry_hint is not None:
                        backoff = retry_hint
                    else:
                        backoff = min(16.0, (2.0 ** attempt) + random.uniform(0.1, 0.5))
                    self._sleep(backoff)
                    attempt += 1
                    continue

                if kind == "rate_limit":
                    extra = ""
                    if provider.provider_name == "groq":
                        if not self.openai_fallback_enabled:
                            extra = (
                                " (Active provider: groq; OpenAI fallback is disabled — "
                                "set LLM_PROVIDER=openai or LLM_ENABLE_OPENAI_FALLBACK=true in .env / Streamlit Secrets.)"
                            )
                        elif not (
                            "openai" in self._providers
                            and self._providers["openai"].is_configured()
                        ):
                            extra = (
                                " (Active provider: groq; OPENAI_API_KEY is not configured for fallback.)"
                            )
                    else:
                        safe_detail = _sanitize_error_text(str(exc), api_key)
                        hint_sec = _extract_retry_after_seconds(exc)
                        if hint_sec is not None:
                            extra = f" (Temporary rate limit — try again in ~{int(round(hint_sec))}s.)"
                        elif safe_detail:
                            extra = f" (Detail: {safe_detail[:120]})"
                    raise LLMRateLimitError(
                        f"{provider.provider_name.title()} API rate limit or quota reached. "
                        f"Please wait a moment and click Retry.{extra}"
                    ) from None
                if kind == "timeout":
                    raise LLMServiceError(
                        f"The {provider.provider_name.title()} AI request timed out after "
                        f"{self.timeout_seconds} seconds. Please click Retry."
                    ) from None
                if kind == "json_mode_failed":
                    raise LLMInvalidResponseError(
                        f"{provider.provider_name.title()} could not format a valid JSON response for this batch. "
                        "Please click Retry."
                    ) from None

                safe_msg = _sanitize_error_text(str(exc), api_key)
                raise LLMServiceError(
                    f"AI service temporarily unavailable ({safe_msg[:180]}). Please try again."
                ) from None

        raise LLMServiceError(
            f"AI request failed after retries ({_sanitize_error_text(str(last_error), api_key)[:150]})."
        )

    def generate_structured_json(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: Type[T],
        operation: str = "curriculum_analysis",
        temperature: Optional[float] = None,
        max_output_tokens: Optional[int] = None,
        use_cache: bool = True,
    ) -> LLMCallResult:
        """Invoke active LLM provider (with optional Groq->OpenAI fallback), validate via Pydantic, cache, and log cost."""
        eff_temp = self.temperature if temperature is None else float(temperature)
        eff_max_tokens = (
            int(max_output_tokens)
            if max_output_tokens is not None
            else self.max_output_tokens
        )
        cache_key = self._compute_cache_key(
            temperature=eff_temp,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            schema_name=response_model.__name__,
        )

        # 1. Persistent cache hit (0 API calls, 0 spend — works even if daily limit is reached!)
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
                        provider=cached.get("provider", "groq"),
                        estimated_cost_usd=0.0,
                        fallback_used=False,
                    )
                    return LLMCallResult(
                        data=validated,
                        raw_json=cached["response_json"],
                        model=cached["model"],
                        provider=cached.get("provider", "groq"),
                        cached=True,
                        fallback_used=False,
                        estimated_cost_usd=0.0,
                    )
                except Exception:
                    pass

        # 2. Enforce daily spending cap BEFORE making any live provider request
        self._enforce_daily_spend_limit()

        primary = self.get_provider()
        fallback_used = False
        openai_provider = self._providers.get("openai")
        can_fallback_to_openai = (
            primary.provider_name == "groq"
            and self.openai_fallback_enabled
            and openai_provider is not None
            and openai_provider.is_configured()
        )

        try:
            raw_output = self._invoke_provider_with_backoff(
                provider=primary,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=eff_temp,
                max_tokens=eff_max_tokens,
                # Fail over quickly to OpenAI when fallback is explicitly enabled instead of stalling on long retries
                retries_override=min(self.max_retries, 1) if can_fallback_to_openai else None,
            )
        except LLMRateLimitError:
            # Explicit Groq -> OpenAI fallback ONLY when enabled and OpenAI is configured
            if can_fallback_to_openai and openai_provider is not None:
                self._enforce_daily_spend_limit()
                raw_output = self._invoke_provider_with_backoff(
                    provider=openai_provider,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    temperature=eff_temp,
                    max_tokens=eff_max_tokens,
                )
                fallback_used = True
            else:
                raise

        # 3. Parse JSON (repairing unescaped LaTeX backslashes if needed) & validate strictly with Pydantic
        try:
            parsed_obj = _parse_json_resilient(raw_output.content)
        except (json.JSONDecodeError, LLMInvalidResponseError) as exc:
            raise LLMInvalidResponseError(
                "The AI returned an improperly formatted response instead of valid JSON. "
                "Please click Retry."
            ) from exc

        try:
            validated_model = response_model.model_validate(parsed_obj)
        except PydanticValidationError as exc:
            raise LLMInvalidResponseError(
                "The AI output did not match the required structured schema. Please click Retry."
            ) from exc

        canonical_json = validated_model.model_dump_json()
        estimated_cost = estimate_llm_cost_usd(
            provider=raw_output.provider,
            model=raw_output.model,
            prompt_tokens=raw_output.prompt_tokens,
            completion_tokens=raw_output.completion_tokens,
        )

        # 4. Persist validated response to cache and log usage + cost
        if self.db is not None:
            if use_cache:
                self.db.save_cached_llm_response(
                    cache_key=cache_key,
                    model=raw_output.model,
                    response_json=canonical_json,
                    prompt_tokens=raw_output.prompt_tokens,
                    completion_tokens=raw_output.completion_tokens,
                    total_tokens=raw_output.total_tokens,
                    provider=raw_output.provider,
                )
            self.db.log_llm_usage(
                model=raw_output.model,
                operation=operation,
                prompt_tokens=raw_output.prompt_tokens,
                completion_tokens=raw_output.completion_tokens,
                total_tokens=raw_output.total_tokens,
                cached=False,
                provider=raw_output.provider,
                estimated_cost_usd=estimated_cost,
                fallback_used=fallback_used,
            )

        return LLMCallResult(
            data=validated_model,
            raw_json=canonical_json,
            model=raw_output.model,
            provider=raw_output.provider,
            cached=False,
            fallback_used=fallback_used,
            prompt_tokens=raw_output.prompt_tokens,
            completion_tokens=raw_output.completion_tokens,
            total_tokens=raw_output.total_tokens,
            estimated_cost_usd=estimated_cost,
        )

    def get_usage_summary(self) -> Dict[str, Any]:
        """Return aggregate LLM usage, cache hits, and estimated USD cost."""
        if self.db is None:
            return {
                "total_calls": 0,
                "cache_hits": 0,
                "fallback_calls": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "estimated_cost_usd": 0.0,
                "today_spend_usd": 0.0,
            }
        return self.db.get_llm_usage_summary()

    def get_usage_by_provider(self) -> Dict[str, Dict[str, Any]]:
        """Return per-provider usage and estimated cost breakdown."""
        if self.db is None:
            return {}
        return self.db.get_llm_usage_by_provider()


class GroqLLMService(LLMService):
    """Backwards-compatible Groq-focused wrapper inheriting the full multi-provider LLMService."""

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
        openai_client: Optional[Any] = None,
        openai_model: Optional[str] = None,
        openai_api_key_provider: Optional[Callable[[], str]] = None,
        provider_name: Optional[str] = None,
        enable_openai_fallback: Optional[bool] = None,
        daily_spend_limit_usd: Optional[float] = None,
        max_output_tokens: Optional[int] = None,
    ) -> None:
        groq_prov = GroqProvider(
            model=model,
            api_key_provider=api_key_provider,
            chat_client=chat_client,
        )
        openai_prov = OpenAIProvider(
            model=openai_model,
            api_key_provider=openai_api_key_provider,
            chat_client=openai_client,
        )
        # Preserve legacy tests that instantiate GroqLLMService(chat_client=...) expecting Groq primary
        effective_provider = provider_name or (
            "groq" if (chat_client is not None or api_key_provider is not None) else None
        )
        super().__init__(
            db_manager=db_manager,
            provider_name=effective_provider,
            providers={"groq": groq_prov, "openai": openai_prov},
            temperature=temperature,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
            max_output_tokens=max_output_tokens,
            daily_spend_limit_usd=daily_spend_limit_usd,
            enable_openai_fallback=enable_openai_fallback,
            sleep_fn=sleep_fn,
        )
