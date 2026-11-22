from collections.abc import AsyncIterator
from typing import Any, cast

import instructor
import litellm
from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper
from litellm.router import Router
from litellm.types.utils import ModelResponse
import structlog
import time
from pydantic import BaseModel
from typing import TypeVar


log = structlog.get_logger()

T = TypeVar("T", bound=BaseModel)

# Cost per 1M tokens (USD). Update as pricing changes.
MODEL_COSTS: dict[str, dict[str, float]] = {
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "gpt-4o": {"input": 2.50, "output": 10.00},
    "claude-haiku-4-5": {"input": 1.00, "output": 5.00},
    "claude-haiku-4-5-20251001": {"input": 1.00, "output": 5.00},
    "claude-sonnet-4-5": {"input": 3.00, "output": 15.00},
}


def normalise_model_name(model: str) -> str:
    """Strip provider prefixes like ``anthropic/`` that LiteLLM may emit."""
    return model.split("/", 1)[1] if "/" in model else model


def provider_from_model(model: str) -> str:
    name = normalise_model_name(model).lower()
    if name.startswith("claude"):
        return "anthropic"
    if name.startswith(("gpt", "o1", "o3")):
        return "openai"
    return "unknown"


def estimate_cost(model: str, tokens_in: int, tokens_out: int) -> float:
    """USD cost of a call; 0.0 for models missing from ``MODEL_COSTS``."""
    costs = (
        MODEL_COSTS.get(normalise_model_name(model))
        or MODEL_COSTS.get(model)
        or {"input": 0.0, "output": 0.0}
    )
    return round((tokens_in * costs["input"] + tokens_out * costs["output"]) / 1_000_000, 6)


def build_call_meta(model: str, completion: Any, latency_ms: int) -> dict[str, Any]:
    """Observability record of one call: model, provider, latency, tokens and cost."""
    usage = getattr(completion, "usage", None)
    tokens_in = getattr(usage, "prompt_tokens", 0) or 0
    tokens_out = getattr(usage, "completion_tokens", 0) or 0
    return {
        "model": normalise_model_name(model),
        "provider": provider_from_model(model),
        "latency_ms": latency_ms,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "cost_usd": estimate_cost(model, tokens_in, tokens_out),
    }

class LLMWrapper:
    def __init__(
        self, primary_model, fallback_model, openai_api_key, anthropic_api_key, timeout: int = 30
    ) -> None:
        self.primary_model = primary_model
        self.fallback_model = fallback_model
        self.openai_api_key = openai_api_key
        self.anthropic_api_key = anthropic_api_key
        self.timeout = timeout
        # Instructor wraps litellm.completion: validated Pydantic output with
        # automatic re-prompting when a validator raises.
        self._instructor = instructor.from_litellm(litellm.completion)
        self.router = Router(
            model_list=[
                {
                    "model_name": "estimator",  # alias de modelo para balanceo
                    "litellm_params": {
                        "model": primary_model,
                        "api_key": openai_api_key,
                    },
                },
                {
                    "model_name": "estimator-fallback",
                    "litellm_params": {
                        "model": fallback_model,
                        "api_key": anthropic_api_key,
                    },
                },
            ],
            fallbacks=[{"estimator": ["estimator-fallback"]}],
            num_retries=2,
        )

    def _build_call_kwargs(
        self,
        *,
        messages: list[dict],
        max_tokens: int,
        stream: bool = False,
        response_format: type[BaseModel] | None = None,
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "messages": messages,
            "max_tokens": max_tokens,
        }
        if stream:
            kwargs["stream"] = True
        if response_format is not None:
            kwargs["response_format"] = response_format

        return kwargs

    def _structured_call(
        self,
        *,
        model: str,
        messages: list[dict],
        response_model: type[T],
        max_tokens: int,
        max_retries: int,
    ) -> tuple[T, dict[str, Any]]:
        """One Instructor call on a specific model, returning the result and its meta."""
        api_key = (
            self.anthropic_api_key
            if provider_from_model(model) == "anthropic"
            else self.openai_api_key
        )
        t0 = time.perf_counter()
        log.info(
            "llm_structured_call_started",
            model=model,
            response_model=response_model.__name__,
        )
        try:
            result, completion = self._instructor.chat.completions.create_with_completion(
                model=model,
                api_key=api_key,
                timeout=self.timeout,
                messages=cast(Any, messages),
                response_model=response_model,
                max_tokens=max_tokens,
                max_retries=max_retries,
            )
        except Exception as exc:  # noqa: BLE001
            log.warning(
                "llm_structured_call_failed",
                model=model,
                error_type=type(exc).__name__,
                error=str(exc)[:300],
                latency_ms=int((time.perf_counter() - t0) * 1000),
            )
            raise
        meta = build_call_meta(model, completion, int((time.perf_counter() - t0) * 1000))
        log.info("llm_structured_call_completed", **meta)
        return result, meta

    def complete_structured(
        self,
        messages: list[dict],
        max_tokens: int,
        response_model: type[T],
        max_retries: int = 3,
    ) -> tuple[T, dict[str, Any]]:
        """Return a validated ``response_model`` instance and call metadata.

        Instructor re-prompts the model (feeding back the validator's error)
        up to ``max_retries`` times. Falls back to ``fallback_model`` if the
        primary model call fails. ``meta`` carries ``model``, ``provider``,
        ``latency_ms``, ``tokens_in``, ``tokens_out`` and ``cost_usd``.
        """
        last_exc: Exception | None = None
        for model in (self.primary_model, self.fallback_model):
            try:
                return self._structured_call(
                    model=model,
                    messages=messages,
                    response_model=response_model,
                    max_tokens=max_tokens,
                    max_retries=max_retries,
                )
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
        assert last_exc is not None
        raise last_exc

    def complete_structured_chat(
        self,
        *,
        messages: list[dict],
        response_model: type[T],
        model_override: str | None = None,
        max_tokens: int = 4000,
        max_retries: int = 3,
    ) -> tuple[T, dict[str, Any]]:
        """Structured call on one specific model (no fallback).

        Used by the auxiliary calls (summarizer, critic, anchor classifier)
        that pin a cheap model through ``model_override``.
        """
        return self._structured_call(
            model=model_override or self.primary_model,
            messages=messages,
            response_model=response_model,
            max_tokens=max_tokens,
            max_retries=max_retries,
        )

    @staticmethod
    def response_meta(response: ModelResponse, latency_ms: int = 0) -> dict[str, Any]:
        """Observability record for a plain ``complete``/``complete_messages`` response."""
        return build_call_meta(response.model or "", response, latency_ms)

    def complete(
        self,
        system_prompt: str,
        user_message: str,
        max_tokens: int,
        response_format: type[BaseModel] | None = None,
    ) -> ModelResponse:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ]

        kwargs = self._build_call_kwargs(
            messages=messages,
            max_tokens=max_tokens,
            response_format=response_format,
        )

        t0 = time.perf_counter()
        response = self.router.completion(
            model="estimator",
            **kwargs
        )

        if not isinstance(response, ModelResponse):
            raise TypeError(f"Expected ModelResponse, got {type(response).__name__}")

        log.info(
            "llm_call_completed",
            **self.response_meta(response, int((time.perf_counter() - t0) * 1000)),
        )
        return response

    def complete_messages(
        self,
        messages: list[dict],
        max_tokens: int,
        response_format: type[BaseModel] | None = None,
    ) -> ModelResponse:
        """Complete from a full message list (system + history + new user message)."""
        kwargs = self._build_call_kwargs(
            messages=messages, max_tokens=max_tokens, response_format=response_format
        )
        t0 = time.perf_counter()
        response = self.router.completion(model="estimator", **kwargs)

        if not isinstance(response, ModelResponse):
            raise TypeError(f"Expected ModelResponse, got {type(response).__name__}")

        log.info(
            "llm_call_completed",
            **self.response_meta(response, int((time.perf_counter() - t0) * 1000)),
        )
        return response

    async def complete_stream(
        self, system_prompt: str, user_message: str, max_tokens: int
    ) -> AsyncIterator[str]:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ]

        kwargs = self._build_call_kwargs(
            messages=messages,
            max_tokens=max_tokens,
            stream=True,
        )

        stream = await self.router.acompletion(model="estimator", **kwargs)
        if not isinstance(stream, CustomStreamWrapper):
            raise TypeError(f"Expected CustomStreamWrapper, got {type(stream).__name__}")

        async for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content
