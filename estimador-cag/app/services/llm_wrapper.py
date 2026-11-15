from collections.abc import AsyncIterator
from typing import Any

from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper
from litellm.router import Router
from litellm.types.utils import ModelResponse
import structlog
from pydantic import BaseModel


log = structlog.get_logger()

class LLMWrapper:
    def __init__(self, primary_model, fallback_model, openai_api_key, anthropic_api_key) -> None:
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
