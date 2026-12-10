"""Common LLM provider interface and concrete OpenAI / Groq provider adapters."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI

from config import (
    get_groq_api_key,
    get_groq_model,
    get_openai_api_key,
    get_openai_model,
    get_openai_reasoning_effort,
)


@dataclass
class RawLLMOutput:
    """Provider-agnostic raw response payload with token usage metadata."""

    content: str
    provider: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


def extract_token_usage(response: Any) -> Dict[str, int]:
    """Extract input/output/total token counts from LangChain AIMessage metadata."""
    usage_meta = getattr(response, "usage_metadata", None)
    if isinstance(usage_meta, dict):
        p = int(usage_meta.get("input_tokens") or 0)
        c = int(usage_meta.get("output_tokens") or 0)
        t = int(usage_meta.get("total_tokens") or (p + c))
        return {"prompt_tokens": p, "completion_tokens": c, "total_tokens": t}

    resp_meta = getattr(response, "response_metadata", None)
    if isinstance(resp_meta, dict):
        tok = resp_meta.get("token_usage") or resp_meta.get("usage") or {}
        if isinstance(tok, dict):
            p = int(tok.get("prompt_tokens") or 0)
            c = int(tok.get("completion_tokens") or 0)
            t = int(tok.get("total_tokens") or (p + c))
            return {"prompt_tokens": p, "completion_tokens": c, "total_tokens": t}

    return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}


class BaseLLMProvider(ABC):
    """Abstract interface implemented by every LLM provider (Groq, OpenAI, future providers)."""

    provider_name: str = "base"

    @abstractmethod
    def get_model(self) -> str:
        """Return the active model name for this provider."""

    @abstractmethod
    def is_configured(self) -> bool:
        """Return True if credentials (or a test mock client) are ready for this provider."""

    @abstractmethod
    def get_api_key_for_redaction(self) -> str:
        """Return raw API key strictly for redacting accidental error leaks (never logged)."""

    @abstractmethod
    def invoke_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_output_tokens: int,
        timeout_seconds: int,
        use_json_mode: bool = True,
    ) -> RawLLMOutput:
        """Execute a structured-JSON completion call and return RawLLMOutput."""


class GroqProvider(BaseLLMProvider):
    """Groq LLM provider adapter using LangChain ChatGroq."""

    provider_name: str = "groq"

    def __init__(
        self,
        model: Optional[str] = None,
        api_key_provider: Optional[Callable[[], str]] = None,
        chat_client: Optional[Any] = None,
    ) -> None:
        self._explicit_model = (model or "").strip() or None
        self._api_key_provider = api_key_provider or get_groq_api_key
        self._injected_client = chat_client

    def get_model(self) -> str:
        return self._explicit_model or get_groq_model()

    def is_configured(self) -> bool:
        if self._injected_client is not None:
            return True
        return bool(self._api_key_provider())

    def get_api_key_for_redaction(self) -> str:
        if self._injected_client is not None:
            return ""
        return self._api_key_provider()

    def invoke_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_output_tokens: int,
        timeout_seconds: int,
        use_json_mode: bool = True,
    ) -> RawLLMOutput:
        active_model = self.get_model()
        if self._injected_client is not None:
            client = self._injected_client
        else:
            api_key = self._api_key_provider()
            groq_kwargs: Dict[str, Any] = {
                "api_key": api_key,
                "model": active_model,
                "temperature": float(temperature),
                "max_tokens": int(max_output_tokens),
                "timeout": int(timeout_seconds),
                "max_retries": 0,
            }
            if use_json_mode:
                groq_kwargs["model_kwargs"] = {
                    "response_format": {"type": "json_object"}
                }
            client = ChatGroq(**groq_kwargs)

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]
        response = client.invoke(messages)
        content = response.content if hasattr(response, "content") else str(response)
        usage = extract_token_usage(response)
        return RawLLMOutput(
            content=str(content),
            provider=self.provider_name,
            model=active_model,
            prompt_tokens=usage["prompt_tokens"],
            completion_tokens=usage["completion_tokens"],
            total_tokens=usage["total_tokens"],
        )


class OpenAIProvider(BaseLLMProvider):
    """OpenAI LLM provider adapter using LangChain ChatOpenAI (defaults to gpt-5.4-mini)."""

    provider_name: str = "openai"

    def __init__(
        self,
        model: Optional[str] = None,
        api_key_provider: Optional[Callable[[], str]] = None,
        chat_client: Optional[Any] = None,
    ) -> None:
        self._explicit_model = (model or "").strip() or None
        self._api_key_provider = api_key_provider or get_openai_api_key
        self._injected_client = chat_client

    def get_model(self) -> str:
        return self._explicit_model or get_openai_model()

    def is_configured(self) -> bool:
        if self._injected_client is not None:
            return True
        return bool(self._api_key_provider())

    def get_api_key_for_redaction(self) -> str:
        if self._injected_client is not None:
            return ""
        return self._api_key_provider()

    def invoke_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_output_tokens: int,
        timeout_seconds: int,
        use_json_mode: bool = True,
    ) -> RawLLMOutput:
        active_model = self.get_model()
        if self._injected_client is not None:
            client = self._injected_client
        else:
            api_key = self._api_key_provider()
            kwargs: Dict[str, Any] = {
                "api_key": api_key,
                "model": active_model,
                "temperature": float(temperature),
                "max_tokens": int(max_output_tokens),
                "timeout": int(timeout_seconds),
                "max_retries": 0,
            }
            # GPT-5 / o-series reasoning models count invisible reasoning tokens inside max_completion_tokens.
            # Defaulting reasoning_effort='low' prevents exhausting the output budget before JSON closes.
            lower_model = active_model.lower()
            is_reasoning_model = (
                (lower_model.startswith("gpt-5") and "chat" not in lower_model)
                or lower_model.startswith(("o1", "o3", "o4"))
            )
            if is_reasoning_model:
                kwargs["reasoning_effort"] = get_openai_reasoning_effort()
            if use_json_mode:
                kwargs["model_kwargs"] = {"response_format": {"type": "json_object"}}
            client = ChatOpenAI(**kwargs)

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]
        response = client.invoke(messages)
        content = response.content if hasattr(response, "content") else str(response)
        usage = extract_token_usage(response)
        return RawLLMOutput(
            content=str(content),
            provider=self.provider_name,
            model=active_model,
            prompt_tokens=usage["prompt_tokens"],
            completion_tokens=usage["completion_tokens"],
            total_tokens=usage["total_tokens"],
        )
