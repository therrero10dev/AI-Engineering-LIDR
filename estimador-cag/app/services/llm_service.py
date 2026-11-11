import asyncio
import json
import re
from collections.abc import AsyncIterator

import structlog
from openai import AsyncOpenAI, OpenAI

from app.config import Settings, get_settings
from app.dependencies import get_llm_wrapper
from app.prompts.loader import render_conversational_prompt
from app.schemas.estimations import DetailLevel, OutputFormat, ProjectType
from app.sessions.models import Session

log = structlog.get_logger()

MAX_TOKENS = 4000
PROMPT_VERSION = "v1"
CONVERSATIONAL_PROMPT_VERSION = "v2"
METADATA_MAX_TOKENS = 500
METADATA_EXTRACTION_PROMPT = (
    "You extract project facts from an estimation conversation turn. "
    "Return ONLY a JSON object with the keys project_name (string|null), "
    "assumed_team_size (integer|null), mentioned_technologies (list of strings) "
    "and agreed_scope (string|null, one or two sentences). "
    "Include only facts stated or confirmed in this turn; use null / [] for anything "
    "not mentioned. Do not repeat facts from <current_metadata> unless they changed."
)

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


    async def conversational_estimate(
        self,
        transcription: str,
        session: Session,
        project_type: ProjectType,
        detail_level: DetailLevel,
        output_format: OutputFormat,
    ) -> dict[str, str]:
        """Session-aware estimate.

        `transcription` is already enriched with the attachments' text. Builds the
        v2 prompt from the session metadata, sends it with the history window, then
        records the turn and merges new project facts into the session.
        """
        system, user = render_conversational_prompt(
            transcription, project_type, detail_level, output_format,
            session.project_metadata,
        )
        messages = [
            {"role": "system", "content": system},
            *session.conversation_history.get_messages(),
            {"role": "user", "content": user},
        ]
        response = await asyncio.to_thread(
            self.llmWrapper.complete_messages, messages, MAX_TOKENS
        )
        answer = response.choices[0].message.content or ""

        session.add_message(transcription, answer)
        await self._update_metadata(session, transcription, answer)

        return {
            "text": answer,
            "model": response.model or "",
            "prompt_version": CONVERSATIONAL_PROMPT_VERSION,
        }

    async def _update_metadata(self, session: Session, transcription: str, answer: str) -> None:
        """Extract new project facts from the exchange and merge them into the session."""
        current = session.project_metadata.model_dump_json()
        messages = [
            {"role": "system", "content": METADATA_EXTRACTION_PROMPT},
            {
                "role": "user",
                "content": (
                    f"<current_metadata>{current}</current_metadata>\n"
                    f"<user_message>\n{transcription}\n</user_message>\n"
                    f"<assistant_response>\n{answer}\n</assistant_response>"
                ),
            },
        ]
        try:
            response = await asyncio.to_thread(
                self.llmWrapper.complete_messages, messages, METADATA_MAX_TOKENS
            )
            raw = (response.choices[0].message.content or "").strip()
            raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw)
            update = json.loads(raw)
            if isinstance(update, dict):
                session.project_metadata.merge(update)
        except Exception:
            # Metadata is best-effort: never fail the estimation because of it.
            log.warning("metadata_update_failed", session_id=session.session_id, exc_info=True)

    async def estimate_stream(self, system_prompt: str, user_message: str) -> AsyncIterator[str]:
        async for text in self.llmWrapper.complete_stream(
            system_prompt, user_message, MAX_TOKENS
        ):
            yield text
