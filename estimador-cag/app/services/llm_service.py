from collections.abc import AsyncIterator

from openai import AsyncOpenAI, OpenAI

from app.config import Settings, get_settings
from app.dependencies import get_llm_wrapper

MAX_TOKENS = 4000
PROMPT_VERSION = "v1"

class LLMService:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.llmWrapper = get_llm_wrapper()

    async def estimate(self, system_prompt: str, user_message: str) -> dict[str, str]:
        response = self.llmWrapper.complete(
            system_prompt, user_message, MAX_TOKENS
        )
        return {
            "text": response.choices[0].message.content or "",
            "model": response.model or "",
            "prompt_version": PROMPT_VERSION,
        }


    async def estimate_stream(self, system_prompt: str, user_message: str) -> AsyncIterator[str]:
        async for text in self.llmWrapper.complete_stream(
            system_prompt, user_message, MAX_TOKENS
        ):
            yield text
