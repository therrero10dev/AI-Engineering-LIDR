from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    OPENAI_API_KEY: str | None = None
    ANTHROPIC_API_KEY: str | None = None
    LLM_PROVIDER: Literal["openai", "anthropic"] = "openai"
    LLM_MODEL: str = "gpt-4o-mini"
    APP_ENV: Literal["development", "staging", "production"] = "development"
    LOG_LEVEL: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "DEBUG"

    # --- Session 3 fields (LiteLLM wrapper) ---
    PRIMARY_MODEL: str = "gpt-4o-mini"
    FALLBACK_MODEL: str = "claude-haiku-4-5-20251001"

    # --- Session 4 fields (exact + semantic cache) ---
    REDIS_URL: str = "redis://localhost:6379"
    CACHE_TTL: int = 86400
    LLM_TIMEOUT: int = 30
    EMBEDDING_MODEL: str = "text-embedding-3-small"
    SEMANTIC_CACHE_THRESHOLD: float = 0.85
    SEMANTIC_CACHE_TTL: int = 86400
    # When True, the semantic cache logs potential hits but never serves them.
    SEMANTIC_CACHE_LOG_ONLY: bool = False

    # --- Session 5 advanced: memory compression, tier and Actor-Critic-Boss ---
    # MAX_CONVERSATION_TURNS counts user+assistant pairs kept in the sliding window.
    MAX_CONVERSATION_TURNS: int = 6
    # "heuristic" (regex over key phrases) or "llm" (binary classifier via Instructor).
    ANCHOR_DETECTION_MODE: Literal["heuristic", "llm"] = "heuristic"
    # Cheap models for the auxiliary calls (summarizer, anchor classifier, critic).
    COMPRESSION_MODEL: str = "gpt-4o-mini"
    CRITIC_MODEL: str = "gpt-4o-mini"
    # Each Boss iteration = 1 actor + 1 critic call.
    BOSS_MAX_ITERATIONS: int = 3
    CONVERSATIONAL_PROMPT_VERSION: str = "v3"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

@lru_cache
def get_settings() -> Settings:
    return Settings()
