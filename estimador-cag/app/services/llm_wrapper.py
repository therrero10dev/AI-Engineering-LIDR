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
        primary model call fails.
        """
        last_exc: Exception | None = None
        for model, key in (
            (self.primary_model, self.openai_api_key),
            (self.fallback_model, self.anthropic_api_key),
        ):
            t0 = time.perf_counter()
            log.info(
                "llm_structured_call_started",
                model=model,
                response_model=response_model.__name__,
            )
            try:
                result = self._instructor.chat.completions.create(
                    model=model,
                    api_key=key,
                    timeout=self.timeout,
                    messages=cast(Any, messages),
                    response_model=response_model,
                    max_tokens=max_tokens,
                    max_retries=max_retries,
                )
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                log.warning(
                    "llm_structured_call_failed",
                    model=model,
                    error_type=type(exc).__name__,
                    error=str(exc)[:300],
                    latency_ms=int((time.perf_counter() - t0) * 1000),
                )
                continue
            meta = {"model": model, "latency_ms": int((time.perf_counter() - t0) * 1000)}
            log.info("llm_structured_call_completed", **meta)
            return result, meta
        assert last_exc is not None
        raise last_exc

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

        response = self.router.completion(
            model="estimator",
            **kwargs
        )

        if not isinstance(response, ModelResponse):
            raise TypeError(f"Expected ModelResponse, got {type(response).__name__}")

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
        response = self.router.completion(model="estimator", **kwargs)

        if not isinstance(response, ModelResponse):
            raise TypeError(f"Expected ModelResponse, got {type(response).__name__}")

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
