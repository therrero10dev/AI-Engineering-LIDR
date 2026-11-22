"""FastAPI dependency factories for shared singletons (cache and LLM wrapper)."""

from __future__ import annotations

from functools import lru_cache

import redis
import structlog
from openai import OpenAI

from app.cache.semantic import EstimationSemanticCache
from app.config import get_settings
from app.services.cache import EstimationCache
from app.services.llm_wrapper import LLMWrapper
from app.sessions.store import SessionStore

log = structlog.get_logger()


@lru_cache
def get_session_store() -> SessionStore:
    return SessionStore(max_turns=get_settings().MAX_CONVERSATION_TURNS)


@lru_cache
def get_llm_wrapper() -> LLMWrapper:
    settings = get_settings()
    return LLMWrapper(
        primary_model=settings.PRIMARY_MODEL,
        fallback_model=settings.FALLBACK_MODEL,
        openai_api_key=settings.OPENAI_API_KEY,
        anthropic_api_key=settings.ANTHROPIC_API_KEY,
        timeout=settings.LLM_TIMEOUT,
    )


@lru_cache
def get_openai_client() -> OpenAI | None:
    """Used by the moderation guardrail; None disables moderation."""
    settings = get_settings()
    if not settings.OPENAI_API_KEY:
        return None
    return OpenAI(api_key=settings.OPENAI_API_KEY)


@lru_cache
def get_cache() -> EstimationCache:
    settings = get_settings()
    return EstimationCache.from_url(settings.REDIS_URL, ttl=settings.CACHE_TTL)


@lru_cache
def get_semantic_cache() -> EstimationSemanticCache | None:
    """Semantic cache needs Redis Stack (RediSearch) and an OpenAI key for
    embeddings. Setup errors disable it instead of breaking the pipeline."""
    settings = get_settings()
    if not settings.OPENAI_API_KEY:
        log.warning("semantic_cache_disabled", reason="no_openai_key")
        return None
    try:
        from redisvl.utils.vectorize import OpenAITextVectorizer

        vectorizer = OpenAITextVectorizer(
            model=settings.EMBEDDING_MODEL,
            api_config={"api_key": settings.OPENAI_API_KEY},
        )
        return EstimationSemanticCache(
            redis_client=redis.from_url(settings.REDIS_URL, decode_responses=False),
            vectorizer=vectorizer,
            threshold=settings.SEMANTIC_CACHE_THRESHOLD,
            ttl=settings.SEMANTIC_CACHE_TTL,
            log_only=settings.SEMANTIC_CACHE_LOG_ONLY,
        )
    except Exception as exc:  # noqa: BLE001
        log.warning("semantic_cache_disabled", reason="setup_failed", error=str(exc)[:200])
        return None
