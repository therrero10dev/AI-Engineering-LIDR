from collections.abc import AsyncIterator

from openai import AsyncOpenAI, OpenAI

from app.config import Settings, get_settings
from app.context.examples import EXAMPLES
from app.dependencies import get_llm_wrapper

MAX_TOKENS = 4000

class LLMService:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

        self.client = OpenAI(api_key=self.settings.OPENAI_API_KEY)
        self.async_client = AsyncOpenAI(api_key=self.settings.OPENAI_API_KEY)
        self.llmWrapper = get_llm_wrapper()

    def build_prompt(self) -> str:
        examples = "\n\n".join(
            f"Resumen de reunión:\n{e['meeting_summary']}\n\nEstimación:\n{e['estimation']}"
            for e in EXAMPLES
        )
        return f"""Eres un experto en estimación de proyectos de software.
            Utiliza los siguientes presupuestos históricos como referencia:
            {examples}
            Genera una estimación detallada para el proyecto descrito."""

    async def estimate(self, description: str) -> dict[str, str]:
        response = self.llmWrapper.complete(self.build_prompt(), description, MAX_TOKENS)
        return {
            "estimation": response.choices[0].message.content or "",
            "model": response.model or "",
        }


    async def estimate_stream(self, description: str) -> AsyncIterator[str]:
        async for text in self.llmWrapper.complete_stream(
            self.build_prompt(), description, MAX_TOKENS
        ):
            yield text
