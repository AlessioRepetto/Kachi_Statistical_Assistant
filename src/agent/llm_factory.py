from __future__ import annotations

import importlib
import inspect
import logging
import os
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeVar

from dotenv import load_dotenv
from pydantic import BaseModel, ValidationError


SUPPORTED_PROVIDERS = {"openai", "mistral", "ollama", "ollama_cloud", "gemini"}
ENV_PATH = Path(__file__).resolve().parents[2] / ".env"
REQUEST_TIMEOUT_SECONDS = 120
RETRY_STATUSES = (429, 503)  # a refusal for frequency or a temporary overload: the request was not answered
RETRY_WAITS = (5.0, 15.0)  # seconds before each further attempt when the provider does not say how long to wait
MAX_RETRY_WAIT = 30.0  # a longer wait asked by the provider is an exhausted quota: no further attempt
_sleep = time.sleep  # replaced by the tests
SchemaType = TypeVar("SchemaType", bound=BaseModel)


class LLMConfigurationError(ValueError):
    """Raised when provider settings cannot create a bounded chat model.

    `stage` and `category` are safe diagnostics (never input, output or provider text); the message is unchanged."""

    def __init__(self, message: str = "", *, stage: str = "configuration", category: str = "configuration"):
        super().__init__(message)
        self.stage, self.category = stage, category


class LLMInvocationError(RuntimeError):
    """Raised when a configured model cannot satisfy a required invocation (see `LLMConfigurationError`)."""

    def __init__(self, message: str = "", *, stage: str = "invocation", category: str = "unknown"):
        super().__init__(message)
        self.stage, self.category = stage, category


@dataclass(frozen=True)
class LLMSettings:
    provider: str
    model: str
    api_key: str | None = field(repr=False)
    base_url: str | None
    temperature: float


def load_llm_settings(environ: Mapping[str, str] | None = None) -> LLMSettings:
    if environ is None:
        load_dotenv(dotenv_path=ENV_PATH, override=False)
        environ = os.environ

    provider = environ.get("LLM_PROVIDER", "").strip().lower()
    model = environ.get("LLM_MODEL", "").strip()
    api_key = environ.get("LLM_API_KEY", "").strip() or None
    base_url = environ.get("LLM_BASE_URL", "").strip() or None

    if not provider:
        raise LLMConfigurationError("LLM_PROVIDER is not configured.")
    if provider not in SUPPORTED_PROVIDERS:
        allowed = ", ".join(sorted(SUPPORTED_PROVIDERS))
        raise LLMConfigurationError(f"LLM_PROVIDER not supported. Allowed values: {allowed}.")
    if not model:
        raise LLMConfigurationError("LLM_MODEL is not configured.")
    if provider in {"openai", "mistral", "ollama_cloud", "gemini"} and not api_key:
        raise LLMConfigurationError(f"LLM_API_KEY is required for the provider '{provider}'.")

    temperature_raw = environ.get("LLM_TEMPERATURE", "0").strip() or "0"
    try:
        temperature = float(temperature_raw)
    except ValueError as exc:
        raise LLMConfigurationError("LLM_TEMPERATURE must be a number between 0 and 2.") from exc
    if not 0 <= temperature <= 2:
        raise LLMConfigurationError("LLM_TEMPERATURE must be between 0 and 2.")

    return LLMSettings(
        provider=provider,
        model=model,
        api_key=api_key,
        base_url=base_url,
        temperature=temperature,
    )


def _load_adapter_class(provider: str):
    adapter = {
        "openai": ("langchain_openai", "ChatOpenAI"),
        "mistral": ("langchain_mistralai", "ChatMistralAI"),
        "gemini": ("langchain_google_genai", "ChatGoogleGenerativeAI"),
        "ollama": ("langchain_ollama", "ChatOllama"),
        "ollama_cloud": ("langchain_openai", "ChatOpenAI"),
    }[provider]
    module = importlib.import_module(adapter[0])
    return getattr(module, adapter[1])


def get_chat_model(settings: LLMSettings | None = None):
    """Create a provider-specific model behind one provider-neutral entry point."""
    settings = settings or load_llm_settings()
    if settings.provider == "gemini" and os.environ.get("GOOGLE_GENAI_USE_VERTEXAI", "").strip().lower() in {"true", "1"}:
        raise LLMConfigurationError(
            "Gemini uses the Developer API. Remove GOOGLE_GENAI_USE_VERTEXAI or set it to false."
        )
    adapter_class = _load_adapter_class(settings.provider)
    kwargs: dict[str, Any] = {
        "model": settings.model,
        "temperature": settings.temperature,
    }

    # A request without a timeout can wait forever on a silent connection; each adapter names it differently.
    if settings.provider == "openai":
        kwargs["api_key"] = settings.api_key
        kwargs["use_responses_api"] = True
        kwargs["timeout"] = REQUEST_TIMEOUT_SECONDS
        if settings.base_url:
            kwargs["base_url"] = settings.base_url
    elif settings.provider == "mistral":
        kwargs["api_key"] = settings.api_key
        kwargs["timeout"] = REQUEST_TIMEOUT_SECONDS
        if settings.base_url:
            kwargs["base_url"] = settings.base_url
    elif settings.provider == "gemini":
        kwargs["api_key"] = settings.api_key
        kwargs["vertexai"] = False
        kwargs["request_timeout"] = REQUEST_TIMEOUT_SECONDS
        if settings.base_url:
            kwargs["base_url"] = settings.base_url
    elif settings.provider == "ollama":
        kwargs["base_url"] = settings.base_url or "http://localhost:11434"
        kwargs["client_kwargs"] = {"timeout": REQUEST_TIMEOUT_SECONDS}
    elif settings.provider == "ollama_cloud":
        kwargs["api_key"] = settings.api_key
        kwargs["base_url"] = settings.base_url or "https://ollama.com/v1"
        kwargs["timeout"] = REQUEST_TIMEOUT_SECONDS

    return adapter_class(**kwargs)


def _safe_provider_error(exc: Exception) -> str:
    """Map provider failures to useful messages without exposing response contents."""
    error_name = type(exc).__name__.lower()
    status_code = getattr(exc, "status_code", None)
    if status_code is None:
        response = getattr(exc, "response", None)
        status_code = getattr(response, "status_code", None)

    if status_code == 401 or "authentication" in error_name:
        return "The provider rejected the authentication. Check LLM_API_KEY."
    if status_code == 404 or "notfound" in error_name or "not_found" in error_name:
        return (
            "The provider does not recognize the configured model or endpoint. "
            "Check that LLM_MODEL is an identifier available through the provider's API."
        )
    if status_code == 429 or "ratelimit" in error_name or "rate_limit" in error_name:
        return "The provider rejected the request because of a rate or quota limit."
    if "timeout" in error_name:
        return "The provider did not respond within the available time."
    if "connection" in error_name or "connect" in error_name:
        return "It was not possible to reach the configured provider."
    if status_code == 400 or "badrequest" in error_name or "bad_request" in error_name:
        return (
            "The provider rejected the structured request. "
            "Check that LLM_MODEL supports structured output with the configured adapter."
        )
    return "The provider did not complete the structured classification."


def _error_category(exc: Exception) -> str:
    """Safe category of a provider failure: configuration, auth, quota, timeout, transport, schema or unknown."""
    if isinstance(exc, ValidationError):
        return "schema"
    error_name = type(exc).__name__.lower()
    status_code = getattr(exc, "status_code", None)
    if status_code is None:
        status_code = getattr(getattr(exc, "response", None), "status_code", None)
    if status_code == 401 or "authentication" in error_name:
        return "auth"
    if status_code == 404 or "notfound" in error_name or "not_found" in error_name:
        return "configuration"
    if status_code == 429 or "ratelimit" in error_name or "rate_limit" in error_name:
        return "quota"
    if "timeout" in error_name:
        return "timeout"
    if "connection" in error_name or "connect" in error_name:
        return "transport"
    if status_code == 400 or "badrequest" in error_name or "bad_request" in error_name:
        return "schema"
    return "unknown"


def _status(exc: Exception) -> int | None:
    """The HTTP status of a provider failure, from the exception, its response or its code (Gemini)."""
    for value in (getattr(exc, "status_code", None), getattr(getattr(exc, "response", None), "status_code", None),
                  getattr(exc, "code", None)):
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    return None


def _retry_after(exc: Exception) -> float | None:
    """The seconds the provider asks to wait (`Retry-After`), when its response says it."""
    headers = getattr(getattr(exc, "response", None), "headers", None)
    if not hasattr(headers, "get"):
        return None
    value = headers.get("retry-after") or headers.get("Retry-After")
    try:
        return max(float(value), 0.0) if value is not None else None
    except (TypeError, ValueError):  # an HTTP date or another form: the waits of the application
        return None


def retryable(exc: Exception) -> bool:
    """A request the provider refused for frequency or for a temporary overload, before answering."""
    return _status(exc) in RETRY_STATUSES or _error_category(exc) == "quota"


def call_with_retry(call, what: str = "model call", on_retry=None):
    """Every call to a model (structured, conversational, the choices of the assessment): a request refused for
    frequency or temporary overload is sent again, at most `len(RETRY_WAITS)` more times, after the wait the provider
    asks (up to `MAX_RETRY_WAIT` seconds) or the next of `RETRY_WAITS`; a longer wait asked, any other failure and any
    answer received are never repeated. `on_retry(status, wait, attempt)` records each further attempt."""
    for attempt in range(len(RETRY_WAITS) + 1):
        try:
            return call()
        except Exception as exc:
            if attempt == len(RETRY_WAITS) or not retryable(exc):
                raise
            asked = _retry_after(exc)
            if asked is not None and asked > MAX_RETRY_WAIT:
                raise
            wait = RETRY_WAITS[attempt] if asked is None else asked
            status = _status(exc)
            logging.getLogger("sixsigma.agent").warning(
                "Model call refused, new attempt: what=%s status=%s category=%s wait=%.1f attempt=%d", what, status,
                _error_category(exc), wait, attempt + 2)
            if on_retry is not None:
                on_retry(status, wait, attempt + 2)
            _sleep(wait)


def _log_failure(schema: type[BaseModel], stage: str, category: str, exc: Exception) -> None:
    """Server-side diagnostic: schema, stage, category, exception type and (for schema errors) field names of the schema
    only. Never the input, the raw output, the prompt, a key or `str(exc)`."""
    fields: list[str] = []
    if isinstance(exc, ValidationError):
        fields = sorted({str(error["loc"][0]) for error in exc.errors() if error["loc"]
                         and str(error["loc"][0]) in schema.model_fields})
    logging.getLogger("sixsigma.agent").warning(
        "Structured output failed: schema=%s stage=%s category=%s exception=%s fields=%s",
        schema.__name__, stage, category, type(exc).__name__, fields)


def extract_message_text(response: Any) -> str:
    """Normalize provider message content to non-empty plain text."""
    content = getattr(response, "content", response)
    if isinstance(content, str) and content.strip():
        return content.strip()
    if not isinstance(content, list):
        raise ValueError("Empty or unrecognized text response.")

    parts: list[str] = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
            continue
        if isinstance(block, dict):
            text = block.get("text")
        else:
            text = getattr(block, "text", None)
        if isinstance(text, str) and text.strip():
            parts.append(text.strip())
    normalized = "\n".join(parts).strip()
    if not normalized:
        raise ValueError("Empty or unrecognized text response.")
    return normalized


def invoke_structured(
    model: Any,
    schema: type[SchemaType],
    messages: Sequence[Any],
) -> SchemaType:
    """Invoke provider-supported structured output and enforce the Pydantic schema."""
    if not hasattr(model, "with_structured_output"):
        raise LLMConfigurationError(
            "The configured model does not expose the structured output required by the agent."
        )
    try:
        method = model.with_structured_output
        parameters = inspect.signature(method).parameters.values()
        supports_method = any(
            parameter.name == "method" or parameter.kind == inspect.Parameter.VAR_KEYWORD
            for parameter in parameters
        )
        structured_method = (
            "json_schema" if getattr(model, "_llm_type", None) == "chat-google-generative-ai"
            else "function_calling"
        )
        structured_model = (
            method(schema, method=structured_method) if supports_method else method(schema)
        )
    except Exception as exc:
        _log_failure(schema, "binding", "configuration", exc)
        raise LLMConfigurationError(
            "The configured model does not support the structured output required by the agent.",
            stage="binding", category="configuration",
        ) from exc

    try:
        result = call_with_retry(lambda: structured_model.invoke(messages), schema.__name__)
    except Exception as exc:
        category = _error_category(exc)
        _log_failure(schema, "invocation", category, exc)
        raise LLMInvocationError(
            f"{_safe_provider_error(exc)} For safety, no analysis was run.",
            stage="invocation", category=category,
        ) from exc

    try:
        return result if isinstance(result, schema) else schema.model_validate(result)
    except Exception as exc:
        _log_failure(schema, "validation", "schema", exc)
        raise LLMInvocationError(
            "The model returned an invalid classification; no analysis was run.",
            stage="validation", category="schema",
        ) from exc
