"""Unit tests for multi-provider LLMService (OpenAI + Groq, fallback, cost tracking, spend limits)."""

from __future__ import annotations

import json
from typing import Any, Dict, List

import pytest
from pydantic import BaseModel

from services.llm_providers import BaseLLMProvider, GroqProvider, OpenAIProvider, RawLLMOutput
from services.llm_service import (
    LLMRateLimitError,
    LLMService,
    LLMServiceError,
    LLMSpendLimitExceededError,
)
from tests.conftest import FakeAIMessage, MockChatGroq


class _SampleSchema(BaseModel):
    topic: str
    score_ready: bool = True


class _SpyProvider(BaseLLMProvider):
    """Captures max_output_tokens and returns scripted RawLLMOutput or raises scripted exceptions."""

    def __init__(self, provider_name: str, model: str, responses: List[Any], configured: bool = True) -> None:
        self.provider_name = provider_name
        self._model = model
        self._responses = list(responses)
        self._configured = configured
        self.calls: List[Dict[str, Any]] = []

    def get_model(self) -> str:
        return self._model

    def is_configured(self) -> bool:
        return self._configured

    def get_api_key_for_redaction(self) -> str:
        return "sk-secret-test-key-999" if self.provider_name == "openai" else "gsk_secret_test_888"

    def invoke_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_output_tokens: int,
        timeout_seconds: int,
        use_json_mode: bool = True,
    ) -> RawLLMOutput:
        self.calls.append(
            {
                "max_output_tokens": max_output_tokens,
                "temperature": temperature,
                "timeout_seconds": timeout_seconds,
                "use_json_mode": use_json_mode,
            }
        )
        nxt = self._responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt


def test_openai_primary_provider_structured_json_max_tokens_and_cost_tracking(
    temp_env: Dict[str, Any],
) -> None:
    openai_spy = _SpyProvider(
        provider_name="openai",
        model="gpt-5.4-mini",
        responses=[
            RawLLMOutput(
                content=json.dumps({"topic": "Quadratic Equations", "score_ready": True}),
                provider="openai",
                model="gpt-5.4-mini",
                prompt_tokens=1000,
                completion_tokens=500,
                total_tokens=1500,
            )
        ],
    )
    groq_spy = _SpyProvider(provider_name="groq", model="openai/gpt-oss-120b", responses=[])

    svc = LLMService(
        db_manager=temp_env["db"],
        provider_name="openai",
        providers={"groq": groq_spy, "openai": openai_spy},
        max_output_tokens=1024,
        daily_spend_limit_usd=1.00,
        sleep_fn=lambda _s: None,
    )

    res = svc.generate_structured_json("sys", "user prompt", _SampleSchema, operation="test_op")
    assert res.provider == "openai"
    assert res.model == "gpt-5.4-mini"
    assert res.data.topic == "Quadratic Equations"
    assert res.cached is False
    assert res.fallback_used is False
    assert res.estimated_cost_usd > 0.0
    assert openai_spy.calls[0]["max_output_tokens"] == 1024
    assert len(groq_spy.calls) == 0

    by_provider = svc.get_usage_by_provider()
    assert "openai" in by_provider
    assert by_provider["openai"]["prompt_tokens"] == 1000
    assert by_provider["openai"]["completion_tokens"] == 500
    assert by_provider["openai"]["estimated_cost_usd"] == res.estimated_cost_usd


def test_groq_to_openai_fallback_only_when_explicitly_enabled(
    temp_env: Dict[str, Any],
) -> None:
    class RateLimit429(Exception):
        status_code = 429

    # 1. Fallback DISABLED -> Groq 429 raises LLMRateLimitError and OpenAI is NOT called
    groq_fail = _SpyProvider("groq", "openai/gpt-oss-120b", [RateLimit429("429 limit")])
    openai_unused = _SpyProvider("openai", "gpt-5.4-mini", [])
    svc_no_fb = LLMService(
        db_manager=temp_env["db"],
        provider_name="groq",
        providers={"groq": groq_fail, "openai": openai_unused},
        max_retries=0,
        enable_openai_fallback=False,
        daily_spend_limit_usd=1.0,
        sleep_fn=lambda _s: None,
    )
    with pytest.raises(LLMRateLimitError):
        svc_no_fb.generate_structured_json("sys", "fallback test 1", _SampleSchema)
    assert len(openai_unused.calls) == 0

    # 2. Fallback ENABLED -> Groq 429 seamlessly falls back to OpenAI gpt-5.4-mini
    groq_fail2 = _SpyProvider("groq", "openai/gpt-oss-120b", [RateLimit429("429 limit")])
    openai_ok = _SpyProvider(
        "openai",
        "gpt-5.4-mini",
        [
            RawLLMOutput(
                content=json.dumps({"topic": "Inequalities", "score_ready": True}),
                provider="openai",
                model="gpt-5.4-mini",
                prompt_tokens=500,
                completion_tokens=250,
                total_tokens=750,
            )
        ],
    )
    svc_fb = LLMService(
        db_manager=temp_env["db"],
        provider_name="groq",
        providers={"groq": groq_fail2, "openai": openai_ok},
        max_retries=0,
        enable_openai_fallback=True,
        daily_spend_limit_usd=1.0,
        sleep_fn=lambda _s: None,
    )
    res = svc_fb.generate_structured_json("sys", "fallback test 2", _SampleSchema)
    assert res.provider == "openai"
    assert res.model == "gpt-5.4-mini"
    assert res.fallback_used is True
    assert res.data.topic == "Inequalities"
    assert len(openai_ok.calls) == 1

    by_prov = svc_fb.get_usage_by_provider()
    assert by_prov["openai"]["fallback_calls"] == 1


def test_daily_spend_limit_blocks_live_calls_while_allowing_cached_hits(
    temp_env: Dict[str, Any],
) -> None:
    openai_spy = _SpyProvider(
        "openai",
        "gpt-5.4-mini",
        [
            RawLLMOutput(
                content=json.dumps({"topic": "Functions", "score_ready": True}),
                provider="openai",
                model="gpt-5.4-mini",
                prompt_tokens=200_000,   # ~$0.08
                completion_tokens=50_000,  # ~$0.08 -> total ~$0.16 > $0.10 cap!
                total_tokens=250_000,
            ),
            RawLLMOutput(
                content=json.dumps({"topic": "Should Not Run", "score_ready": True}),
                provider="openai",
                model="gpt-5.4-mini",
            ),
        ],
    )

    svc = LLMService(
        db_manager=temp_env["db"],
        provider_name="openai",
        providers={"openai": openai_spy},
        daily_spend_limit_usd=0.10,
        sleep_fn=lambda _s: None,
    )

    # First call runs and exceeds the $0.10 daily limit
    first = svc.generate_structured_json("sys", "cached prompt", _SampleSchema)
    assert first.estimated_cost_usd > 0.10

    # Identical cached request STILL succeeds with $0 cost!
    cached = svc.generate_structured_json("sys", "cached prompt", _SampleSchema)
    assert cached.cached is True
    assert cached.estimated_cost_usd == 0.0
    assert len(openai_spy.calls) == 1

    # Any NEW live request is blocked by LLMSpendLimitExceededError
    with pytest.raises(LLMSpendLimitExceededError):
        svc.generate_structured_json("sys", "brand new prompt", _SampleSchema)
    assert len(openai_spy.calls) == 1


def test_openai_and_groq_api_keys_redacted_in_errors(temp_env: Dict[str, Any]) -> None:
    openai_err = _SpyProvider(
        "openai",
        "gpt-5.4-mini",
        [RuntimeError("Unexpected failure with key sk-proj-supersecret12345")],
    )
    svc = LLMService(
        db_manager=temp_env["db"],
        provider_name="openai",
        providers={"openai": openai_err},
        max_retries=0,
        daily_spend_limit_usd=5.0,
    )
    with pytest.raises(LLMServiceError) as exc_info:
        svc.generate_structured_json("sys", "err prompt", _SampleSchema, use_cache=False)
    assert "sk-proj" not in str(exc_info.value)
    assert "[REDACTED_KEY]" in str(exc_info.value)

    # Verify GroqProvider and OpenAIProvider work with mocked LangChain clients
    g_prov = GroqProvider(model="openai/gpt-oss-120b", chat_client=MockChatGroq([FakeAIMessage('{"topic":"Math"}')]))
    o_prov = OpenAIProvider(model="gpt-5.4-mini", chat_client=MockChatGroq([FakeAIMessage('{"topic":"Science"}')]))
    assert g_prov.is_configured() is True
    assert o_prov.is_configured() is True
    assert o_prov.get_model() == "gpt-5.4-mini"


def test_groq_json_validate_failed_retries_without_strict_json_mode_and_repairs_latex(
    temp_env: Dict[str, Any],
) -> None:
    """When Groq returns 400 json_validate_failed, retry with use_json_mode=False and repair LaTeX escapes."""
    json_mode_err = RuntimeError(
        "Error code: 400 - {'error': {'message': \"Failed to generate JSON. Please adjust your prompt. "
        "See 'failed_generation' for more details.\", 'type': 'invalid_request_error', 'code': 'json_validate_failed'}}"
    )
    # Second response contains single-backslash LaTeX (\sqrt, \leq) inside JSON wrapped in markdown fences
    raw_with_latex = '```json\n' + r'{"topic": "Solve $\sqrt{x} \leq 4$", "score_ready": true}' + '\n```'

    groq_spy = _SpyProvider(
        "groq",
        "openai/gpt-oss-120b",
        [
            json_mode_err,
            RawLLMOutput(
                content=raw_with_latex,
                provider="groq",
                model="openai/gpt-oss-120b",
                prompt_tokens=300,
                completion_tokens=120,
                total_tokens=420,
            ),
        ],
    )

    svc = LLMService(
        db_manager=temp_env["db"],
        provider_name="groq",
        providers={"groq": groq_spy},
        max_retries=0,
        daily_spend_limit_usd=5.0,
    )

    res = svc.generate_structured_json("sys", "generate math questions", _SampleSchema, use_cache=False)
    assert len(groq_spy.calls) == 2
    assert groq_spy.calls[0]["use_json_mode"] is True
    assert groq_spy.calls[1]["use_json_mode"] is False
    assert "\\sqrt{x}" in res.data.topic
    assert "\\leq 4" in res.data.topic


def test_retry_after_hint_parsed_and_rate_limit_message_explains_fallback_state(
    temp_env: Dict[str, Any],
) -> None:
    from services.llm_service import _extract_retry_after_seconds

    assert _extract_retry_after_seconds(RuntimeError("Please try again in 6.5s.")) == pytest.approx(7.0)
    assert _extract_retry_after_seconds(RuntimeError("Please try again in 500ms")) == pytest.approx(0.5)
    assert _extract_retry_after_seconds(RuntimeError("No wait hint here")) is None

    slept: List[float] = []

    class Groq429(Exception):
        status_code = 429

    groq_spy = _SpyProvider(
        "groq",
        "openai/gpt-oss-120b",
        [
            Groq429("Rate limit reached. Please try again in 4.0s."),
            Groq429("Rate limit reached. Please try again in 9.0s."),
        ],
    )
    svc = LLMService(
        db_manager=temp_env["db"],
        provider_name="groq",
        providers={"groq": groq_spy},
        max_retries=1,
        enable_openai_fallback=False,
        sleep_fn=lambda sec: slept.append(sec),
    )
    with pytest.raises(LLMRateLimitError) as exc_info:
        svc.generate_structured_json("sys", "rate limit test", _SampleSchema, use_cache=False)

    assert slept == [4.5]
    assert "Active provider: groq" in str(exc_info.value)
    assert "OpenAI fallback is disabled" in str(exc_info.value)


def test_openai_length_limit_retries_with_higher_output_token_headroom(
    temp_env: Dict[str, Any],
) -> None:
    """When GPT-5 reasoning hits length limit, retry once with doubled max_output_tokens."""
    class LengthFinishReasonError(Exception):
        pass

    openai_spy = _SpyProvider(
        "openai",
        "gpt-5.4-mini",
        [
            LengthFinishReasonError(
                "Could not parse response content as the length limit was reached - CompletionUsage(completion_tokens=2048)"
            ),
            RawLLMOutput(
                content=json.dumps({"topic": "Polynomials", "score_ready": True}),
                provider="openai",
                model="gpt-5.4-mini",
                prompt_tokens=1500,
                completion_tokens=900,
                total_tokens=2400,
            ),
        ],
    )
    svc = LLMService(
        db_manager=temp_env["db"],
        provider_name="openai",
        providers={"openai": openai_spy},
        max_output_tokens=2048,
        max_retries=0,
        daily_spend_limit_usd=5.0,
    )
    res = svc.generate_structured_json("sys", "batch prompt", _SampleSchema, use_cache=False)
    assert res.data.topic == "Polynomials"
    assert len(openai_spy.calls) == 2
    assert openai_spy.calls[0]["max_output_tokens"] == 2048
    assert openai_spy.calls[1]["max_output_tokens"] == 8192


def test_openai_insufficient_quota_fails_fast_with_clear_billing_message(
    temp_env: Dict[str, Any],
) -> None:
    """insufficient_quota should NOT sleep/retry uselessly and should tell the user clearly."""
    class Quota429(Exception):
        status_code = 429

    slept: List[float] = []
    openai_spy = _SpyProvider(
        "openai",
        "gpt-5.4-mini",
        [
            Quota429(
                "Error code: 429 - {'error': {'message': 'You exceeded your current quota, "
                "please check your plan and billing details.', 'type': 'insufficient_quota'}}"
            )
        ],
    )
    svc = LLMService(
        db_manager=temp_env["db"],
        provider_name="openai",
        providers={"openai": openai_spy},
        max_retries=3,
        daily_spend_limit_usd=5.0,
        sleep_fn=lambda s: slept.append(s),
    )
    with pytest.raises(LLMRateLimitError) as exc_info:
        svc.generate_structured_json("sys", "quota test", _SampleSchema, use_cache=False)

    assert len(openai_spy.calls) == 1  # Failed fast, 0 useless retries!
    assert slept == []
    assert "insufficient_quota" in str(exc_info.value)
