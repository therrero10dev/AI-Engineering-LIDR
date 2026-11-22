import asyncio
import json
import re
from collections.abc import AsyncIterator

import structlog

from app.config import Settings, get_settings
from app.dependencies import get_cache, get_llm_wrapper, get_openai_client, get_semantic_cache
from app.guardrails.input import check_input
from app.guardrails.output import enforce_scope_response
from app.prompts.loader import render_conversational_prompt
from app.schemas.critic import CriticFeedback
from app.schemas.estimations import (
    ACBResponse,
    DetailLevel,
    EstimationRequest,
    EstimationResponse,
    EstimationResult,
    OutputFormat,
    ProjectType,
)
from app.services.boss import Boss
from app.services.cache import EstimationCache
from app.services.critic import Critic
from app.sessions.compression import apply_compression
from app.sessions.models import Session
from app.sessions.tier_resolver import Tier, resolve_tier

log = structlog.get_logger()

MAX_TOKENS = 4000
PROMPT_VERSION = "v1"
METADATA_MAX_TOKENS = 500
MAX_VALIDATION_RETRIES = 3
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

    async def check_input(self, text: str) -> None:
        """Input guardrails (moderation, prompt injection, PII). Raises
        InputGuardrailViolation. Runs before any cache so flagged text is never served."""
        await asyncio.to_thread(check_input, text, openai_client=get_openai_client())

    async def estimate(
        self, system_prompt: str, user_message: str, request: EstimationRequest | None = None
    ) -> EstimationResponse:
        """Stateless estimate. Order: exact cache, semantic cache, LLM; only
        validated results are cached. The semantic cache needs ``request``."""
        await self.check_input(request.description if request else user_message)
        cache = get_cache()
        key = EstimationCache.make_key(
            system_prompt=system_prompt,
            user_message=user_message,
            model=self.llmWrapper.primary_model,
            max_tokens=MAX_TOKENS,
            thinking_budget=None,
        )
        cached = await asyncio.to_thread(cache.get, key)
        if cached:
            log.info("estimation_cache_hit", kind="exact", key_prefix=key[:24])
            return EstimationResponse(
                result=EstimationResult.model_validate(cached["result"]),
                prompt_version=PROMPT_VERSION,
                cached=True,
            )

        semantic = get_semantic_cache() if request is not None else None
        if semantic is not None:
            try:
                hit = await asyncio.to_thread(semantic.lookup, request, PROMPT_VERSION)
            except Exception:
                log.warning("semantic_cache_lookup_failed", exc_info=True)
                hit = None
            if hit is not None:
                log.info("estimation_cache_hit", kind="semantic")
                return EstimationResponse(result=hit, prompt_version=PROMPT_VERSION, cached=True)

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ]
        result, _ = await self._structured_call(messages)
        log.info(
            "estimation_generated",
            prompt_version=PROMPT_VERSION,
            confidence_pct=result.confidence_pct,
            total_cost_eur=result.total_cost_eur,
            phases=len(result.phases),
        )

        await asyncio.to_thread(cache.set, key, {"result": result.model_dump(mode="json")})
        if semantic is not None:
            await asyncio.to_thread(semantic.store, request, result, PROMPT_VERSION)
        return EstimationResponse(result=result, prompt_version=PROMPT_VERSION)

    async def _structured_call(self, messages: list[dict]) -> tuple[EstimationResult, str]:
        """Structured call via Instructor: validator errors are fed back to the
        model and it is re-prompted. Returns the result and its JSON."""
        result, _meta = await asyncio.to_thread(
            self.llmWrapper.complete_structured,
            messages,
            MAX_TOKENS,
            EstimationResult,
            MAX_VALIDATION_RETRIES,
        )
        result = enforce_scope_response(result)
        return result, result.model_dump_json()

    async def conversational_estimate(
        self,
        transcription: str,
        session: Session,
        project_type: ProjectType,
        detail_level: DetailLevel,
        output_format: OutputFormat,
        tier: Tier | None = None,
    ) -> EstimationResponse:
        """Session-aware estimate.

        `transcription` is already enriched with the attachments' text. Builds the
        v2 prompt from the session metadata, sends it with the history window, then
        records the turn and merges new project facts into the session.
        """
        resolved_tier, tier_rule = resolve_tier(
            transcript=transcription, metadata=session.project_metadata, override=tier
        )
        session.last_resolved_tier = resolved_tier.value
        session.last_tier_rule = tier_rule

        version = self.settings.CONVERSATIONAL_PROMPT_VERSION
        system, user = render_conversational_prompt(
            transcription, project_type, detail_level, output_format,
            session.project_metadata,
            version=version,
            tier=resolved_tier,
        )
        messages = [
            {"role": "system", "content": system},
            *session.conversation_history.to_messages(),
            {"role": "user", "content": user},
        ]
        result, answer = await self._structured_call(messages)

        log.info(
            "conversational_estimation_generated",
            session_id=session.session_id,
            prompt_version=version,
            confidence_pct=result.confidence_pct,
            total_cost_eur=result.total_cost_eur,
            tier=resolved_tier.value,
            tier_rule=tier_rule,
        )
        await self._close_turn(session, transcription, answer)

        return EstimationResponse(result=result, prompt_version=version)

    async def _close_turn(self, session: Session, transcription: str, answer: str) -> None:
        """Record the turn, compress the history and refresh the project metadata."""
        session.add_message(transcription, answer)
        await asyncio.to_thread(
            apply_compression,
            session.conversation_history,
            llm_wrapper=self.llmWrapper,
            compression_model=self.settings.COMPRESSION_MODEL,
            anchor_detection_mode=self.settings.ANCHOR_DETECTION_MODE,
        )
        await self._update_metadata(session, transcription, answer)

    async def estimate_with_acb(
        self,
        transcription: str,
        session: Session,
        project_type: ProjectType,
        detail_level: DetailLevel,
        output_format: OutputFormat,
        tier: Tier | None = None,
    ) -> ACBResponse:
        """Actor-Critic-Boss variant of ``conversational_estimate``.

        The session records only the final Boss-approved (or synthesised) result:
        intermediate drafts are throwaway, so from the user's side the turn
        produced exactly one assistant message.
        """
        resolved_tier, tier_rule = resolve_tier(
            transcript=transcription, metadata=session.project_metadata, override=tier
        )
        session.last_resolved_tier = resolved_tier.value
        session.last_tier_rule = tier_rule
        version = self.settings.CONVERSATIONAL_PROMPT_VERSION
        history = session.conversation_history.to_messages()

        def actor(critic_feedback: CriticFeedback | None) -> EstimationResult:
            # Re-render each iteration so the critic's feedback is woven into the prompt.
            system, user = render_conversational_prompt(
                transcription, project_type, detail_level, output_format,
                session.project_metadata,
                version=version,
                tier=resolved_tier,
                critic_feedback=critic_feedback,
            )
            messages = [{"role": "system", "content": system}, *history, {"role": "user", "content": user}]
            draft, meta = self.llmWrapper.complete_structured(
                messages, MAX_TOKENS, EstimationResult, MAX_VALIDATION_RETRIES
            )
            log.info(
                "acb_actor_draft",
                with_critic_feedback=critic_feedback is not None,
                confidence_pct=draft.confidence_pct,
                total_cost_eur=draft.total_cost_eur,
                **meta,
            )
            return enforce_scope_response(draft)

        critic = Critic(llm_wrapper=self.llmWrapper, model=self.settings.CRITIC_MODEL)

        def review(draft: EstimationResult) -> CriticFeedback:
            return critic.review(
                transcript=transcription,
                metadata=session.project_metadata,
                tier=resolved_tier,
                result=draft,
            )

        boss = Boss(max_iterations=self.settings.BOSS_MAX_ITERATIONS)
        result, trace = await asyncio.to_thread(boss.run, actor=actor, critic=review)

        log.info(
            "acb_estimation_generated",
            session_id=session.session_id,
            decision=trace.final_decision,
            iterations=trace.iterations_run,
            tier=resolved_tier.value,
            tier_rule=tier_rule,
        )
        await self._close_turn(session, transcription, result.model_dump_json())
        return ACBResponse(result=result, prompt_version=version, acb=trace)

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
